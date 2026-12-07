"""
Full Multi-Dataset Training Script for Retinal Vessel Segmentation.
Trains the GATv2 + Transformer architecture across the multi-dataset consortium:
DRIVE, CHASE, HRF, and FIVES.

Guarantees:
- Saves all checkpoints strictly to checkpoints/segmentation_multidataset/.
- Cryptographically protects checkpoints/best.pt, checkpoints/disease/best.pt,
  and checkpoints/segmentation_pilot/best.pt.
- Evaluates per-dataset metrics across DRIVE, CHASE, HRF, and FIVES at every epoch.
- Fully resumable from latest checkpoint if interrupted.
"""
import os
import sys
import json
import time
import hashlib
import argparse
from pathlib import Path

import numpy as np
import torch
from torch.optim import AdamW
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(r"D:\aiml\retinal_vessel_segmentation")
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.hybrid_model import HybridVesselSegmentationModel
from src.losses import node_loss
from src.reconstruction import reconstruct_mask, binarize
from src.metrics import pixel_metrics

CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints" / "segmentation_multidataset"
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "segmentation_multidataset"
CACHE_DIR = PROJECT_ROOT / "data" / "cache" / "multidataset"

PROTECTED_CHECKPOINTS = [
    PROJECT_ROOT / "checkpoints" / "best.pt",
    PROJECT_ROOT / "checkpoints" / "disease" / "best.pt",
    PROJECT_ROOT / "checkpoints" / "segmentation_pilot" / "best.pt",
    PROJECT_ROOT / "checkpoints" / "segmentation_pilot" / "last.pt",
]


def compute_sha256(filepath: Path) -> str:
    if not filepath.exists():
        return "MISSING"
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(8192):
            h.update(chunk)
    return h.hexdigest()


class MultidatasetDataset(torch.utils.data.Dataset):
    def __init__(self, cache_dir: Path, split: str = "train"):
        self.split_dir = cache_dir / split
        if not self.split_dir.exists():
            raise FileNotFoundError(f"Split directory not found: {self.split_dir}")
        self.files = sorted(list(self.split_dir.glob("*.pt")))
        self.split = split

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, idx: int) -> dict:
        return torch.load(self.files[idx], weights_only=False)

    def summary(self) -> dict:
        counts = {}
        for f in self.files:
            ds = f.name.split("_")[0]
            counts[ds] = counts.get(ds, 0) + 1
        return counts


class MultiDatasetTrainer:
    def __init__(self, model, optimizer, device, num_epochs: int = 25, patience: int = 7, scheduler=None):
        self.model = model
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.device = device
        self.num_epochs = num_epochs
        self.patience = patience

        CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

        self.best_val_dice = 0.0
        self.best_val_loss = float("inf")
        self.best_epoch = 0
        self.start_epoch = 1

        self.history = {
            "epoch": [],
            "train_loss": [],
            "val_loss": [],
            "val_dice": [],
            "val_iou": [],
            "val_sensitivity": [],
            "val_specificity": [],
            "val_accuracy": [],
            "val_precision": [],
            "per_dataset": [],
        }

    def train_epoch(self, dataset):
        self.model.train()
        total_loss = 0.0
        indices = np.random.permutation(len(dataset))

        for idx in indices:
            data = dataset[int(idx)]
            x = data["x"].to(self.device)
            edge_index = data["edge_index"].to(self.device)
            pos = data["pos"].to(self.device)
            y_node = data["y_node"].to(self.device)

            self.optimizer.zero_grad()
            logits = self.model(x, edge_index, pos)
            loss = node_loss(
                logits, y_node,
                lambda_bce=0.5,
                lambda_dice=0.5,
                smooth=1.0,
                max_pos_weight=15.0
            )

            if not torch.isnan(loss) and not torch.isinf(loss):
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                self.optimizer.step()
                total_loss += loss.item()

        return total_loss / max(len(dataset), 1)

    def val_epoch(self, dataset):
        self.model.eval()
        total_loss = 0.0
        all_metrics = []
        by_dataset = {}

        with torch.no_grad():
            for data in dataset:
                ds = data["dataset"]
                x = data["x"].to(self.device)
                edge_index = data["edge_index"].to(self.device)
                pos = data["pos"].to(self.device)
                y_node = data["y_node"].to(self.device)

                logits = self.model(x, edge_index, pos)
                loss = node_loss(
                    logits, y_node,
                    lambda_bce=0.5,
                    lambda_dice=0.5,
                    smooth=1.0,
                    max_pos_weight=15.0
                )
                if not torch.isnan(loss) and not torch.isinf(loss):
                    total_loss += loss.item()

                probs = self.model.predict_proba(x, edge_index, pos).cpu().numpy()
                prob_map = reconstruct_mask(probs, data["label_map"])
                pred_bin = binarize(prob_map, threshold=0.5)
                m = pixel_metrics(pred_bin, data["gt_mask"], data["fov_mask"], prob_map)

                all_metrics.append(m)
                by_dataset.setdefault(ds, []).append(m)

        mean_loss = total_loss / max(len(dataset), 1)
        mean_dice = float(np.mean([m["dice"] for m in all_metrics]))
        mean_iou = float(np.mean([m.get("iou", m["dice"] / (2 - m["dice"] + 1e-8)) for m in all_metrics]))
        mean_sens = float(np.mean([m["sensitivity"] for m in all_metrics]))
        mean_spec = float(np.mean([m["specificity"] for m in all_metrics]))
        mean_acc = float(np.mean([m["accuracy"] for m in all_metrics]))
        mean_prec = float(np.mean([m.get("precision", 0.0) for m in all_metrics]))

        dataset_summary = {}
        for ds, m_list in by_dataset.items():
            dataset_summary[ds] = {
                "dice": round(float(np.mean([m["dice"] for m in m_list])), 4),
                "iou": round(float(np.mean([m.get("iou", m["dice"] / (2 - m["dice"] + 1e-8)) for m in m_list])), 4),
                "sensitivity": round(float(np.mean([m["sensitivity"] for m in m_list])), 4),
                "specificity": round(float(np.mean([m["specificity"] for m in m_list])), 4),
                "accuracy": round(float(np.mean([m["accuracy"] for m in m_list])), 4),
                "precision": round(float(np.mean([m.get("precision", 0.0) for m in m_list])), 4),
                "count": len(m_list),
            }

        return {
            "val_loss": mean_loss,
            "dice": mean_dice,
            "iou": mean_iou,
            "sensitivity": mean_sens,
            "specificity": mean_spec,
            "accuracy": mean_acc,
            "precision": mean_prec,
            "per_dataset": dataset_summary,
        }

    def fit(self, train_dataset, val_dataset):
        print(f"\n{'Epoch':<6} | {'TrainLoss':<10} | {'ValLoss':<10} | {'ValDice':<10} | {'ValIoU':<8} | {'ValSens':<10} | {'ValSpec':<10} | {'DRIVE':<8} | {'CHASE':<8} | {'HRF':<8} | {'FIVES':<8}")
        print("-" * 120)

        epochs_without_improvement = 0

        for epoch in range(self.start_epoch, self.num_epochs + 1):
            t0 = time.time()
            train_loss = self.train_epoch(train_dataset)
            val_res = self.val_epoch(val_dataset)
            if self.scheduler is not None:
                self.scheduler.step()
            elapsed = time.time() - t0

            val_loss = val_res["val_loss"]
            val_dice = val_res["dice"]
            val_iou = val_res["iou"]
            val_sens = val_res["sensitivity"]
            val_spec = val_res["specificity"]
            val_acc = val_res["accuracy"]
            val_prec = val_res["precision"]
            per_ds = val_res["per_dataset"]

            self.history["epoch"].append(epoch)
            self.history["train_loss"].append(round(train_loss, 4))
            self.history["val_loss"].append(round(val_loss, 4))
            self.history["val_dice"].append(round(val_dice, 4))
            self.history["val_iou"].append(round(val_iou, 4))
            self.history["val_sensitivity"].append(round(val_sens, 4))
            self.history["val_specificity"].append(round(val_spec, 4))
            self.history["val_accuracy"].append(round(val_acc, 4))
            self.history["val_precision"].append(round(val_prec, 4))
            self.history["per_dataset"].append(per_ds)

            drive_d = per_ds.get("DRIVE", {}).get("dice", 0.0)
            chase_d = per_ds.get("CHASE", {}).get("dice", 0.0)
            hrf_d = per_ds.get("HRF", {}).get("dice", 0.0)
            fives_d = per_ds.get("FIVES", {}).get("dice", 0.0)

            print(f"{epoch:<6} | {train_loss:<10.4f} | {val_loss:<10.4f} | {val_dice:<10.4f} | {val_iou:<8.4f} | {val_sens:<10.4f} | {val_spec:<10.4f} | {drive_d:<8.4f} | {chase_d:<8.4f} | {hrf_d:<8.4f} | {fives_d:<8.4f} ({elapsed:.1f}s)")

            # Checkpoint save
            if val_dice > self.best_val_dice:
                self.best_val_dice = val_dice
                self.best_val_loss = val_loss
                self.best_epoch = epoch
                epochs_without_improvement = 0
                torch.save(self.model.state_dict(), CHECKPOINT_DIR / "best.pt")
                print(f"       * Saved best model to {CHECKPOINT_DIR / 'best.pt'} (val_dice={val_dice:.4f}, val_iou={val_iou:.4f})")
            else:
                epochs_without_improvement += 1

            # Save last checkpoint (weights only)
            torch.save(self.model.state_dict(), CHECKPOINT_DIR / "last.pt")

            # Save full resumable state (epoch, weights, optimizer, scheduler, history)
            resume_state = {
                "epoch": epoch,
                "model_state_dict": self.model.state_dict(),
                "optimizer_state_dict": self.optimizer.state_dict(),
                "scheduler_state_dict": self.scheduler.state_dict() if self.scheduler else None,
                "best_val_dice": self.best_val_dice,
                "best_epoch": self.best_epoch,
                "history": self.history,
            }
            torch.save(resume_state, CHECKPOINT_DIR / "resume_state.pt")

            # Save history JSON
            with open(CHECKPOINT_DIR / "history.json", "w") as f:
                json.dump(self.history, f, indent=2)
            with open(OUTPUT_DIR / "training_log.json", "w") as f:
                json.dump(self.history, f, indent=2)

            if epochs_without_improvement >= self.patience:
                print(f"\nEarly stopping triggered after {self.patience} epochs without improvement!")
                break

        self._plot_curves()

    def _plot_curves(self):
        epochs = self.history["epoch"]
        if not epochs:
            return
        plt.figure(figsize=(15, 5))

        plt.subplot(1, 2, 1)
        plt.plot(epochs, self.history["train_loss"], "b-o", label="Train Loss")
        plt.plot(epochs, self.history["val_loss"], "r--s", label="Val Loss")
        plt.xlabel("Epoch")
        plt.ylabel("Loss")
        plt.title("Multi-Dataset Training & Validation Loss")
        plt.grid(True, linestyle="--", alpha=0.6)
        plt.legend()

        plt.subplot(1, 2, 2)
        plt.plot(epochs, self.history["val_dice"], "g-o", label="Overall Val Dice", linewidth=2)
        drive_d = [p.get("DRIVE", {}).get("dice", 0) for p in self.history["per_dataset"]]
        chase_d = [p.get("CHASE", {}).get("dice", 0) for p in self.history["per_dataset"]]
        hrf_d = [p.get("HRF", {}).get("dice", 0) for p in self.history["per_dataset"]]
        fives_d = [p.get("FIVES", {}).get("dice", 0) for p in self.history["per_dataset"]]
        plt.plot(epochs, drive_d, label="DRIVE Val Dice", linestyle=":")
        plt.plot(epochs, chase_d, label="CHASE Val Dice", linestyle=":")
        plt.plot(epochs, hrf_d, label="HRF Val Dice", linestyle=":")
        plt.plot(epochs, fives_d, label="FIVES Val Dice", linestyle=":")
        plt.xlabel("Epoch")
        plt.ylabel("Dice Score")
        plt.title("Per-Dataset Validation Dice Progression")
        plt.grid(True, linestyle="--", alpha=0.6)
        plt.legend()

        plt.tight_layout()
        plt.savefig(CHECKPOINT_DIR / "loss_curves.png", dpi=150)
        plt.savefig(OUTPUT_DIR / "loss_curves.png", dpi=150)
        plt.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--patience", type=int, default=6)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    # 1. Cryptographic pre-check of protected checkpoints
    pre_hashes = {str(p): compute_sha256(p) for p in PROTECTED_CHECKPOINTS}
    print("Protected Checkpoints Pre-Run SHA-256:")
    for p, h in pre_hashes.items():
        print(f"  {Path(p).name}: {h}")

    # 2. Datasets
    train_ds = MultidatasetDataset(CACHE_DIR, split="train")
    val_ds = MultidatasetDataset(CACHE_DIR, split="val")
    print(f"\nLoaded Training Dataset: {len(train_ds)} samples {train_ds.summary()}")
    print(f"Loaded Validation Dataset: {len(val_ds)} samples {val_ds.summary()}")

    # 3. Model & Optimizer
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using compute device: {device}")

    model = HybridVesselSegmentationModel(
        node_feat_dim=19,
        gnn_hidden=64,
        gnn_out=64,
        gnn_heads=4,
        gnn_layers=2,
        gnn_dropout=0.2,
        d_model=64,
        transformer_heads=4,
        transformer_layers=1,
        transformer_ff_dim=128,
        transformer_dropout=0.2,
        classifier_hidden=32
    ).to(device)

    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-5)

    # 4. Resume check
    trainer = MultiDatasetTrainer(model, optimizer, device, num_epochs=args.epochs, patience=args.patience, scheduler=scheduler)
    resume_file = CHECKPOINT_DIR / "resume_state.pt"
    if args.resume and resume_file.exists():
        print(f"Resuming from full state checkpoint {resume_file}...")
        state = torch.load(resume_file, weights_only=False)
        model.load_state_dict(state["model_state_dict"])
        optimizer.load_state_dict(state["optimizer_state_dict"])
        if state.get("scheduler_state_dict"):
            scheduler.load_state_dict(state["scheduler_state_dict"])
        trainer.start_epoch = state["epoch"] + 1
        trainer.best_val_dice = state.get("best_val_dice", 0.0)
        trainer.best_epoch = state.get("best_epoch", 0)
        trainer.history = state.get("history", trainer.history)
        print(f"Resumed at epoch {trainer.start_epoch} (best_val_dice={trainer.best_val_dice:.4f} at epoch {trainer.best_epoch})")
    elif args.resume and (CHECKPOINT_DIR / "last.pt").exists():
        print(f"Resuming from {CHECKPOINT_DIR / 'last.pt'}...")
        model.load_state_dict(torch.load(CHECKPOINT_DIR / "last.pt", weights_only=True))
        if (CHECKPOINT_DIR / "history.json").exists():
            with open(CHECKPOINT_DIR / "history.json") as f:
                trainer.history = json.load(f)
            trainer.start_epoch = len(trainer.history["epoch"]) + 1
            trainer.best_val_dice = max(trainer.history["val_dice"]) if trainer.history["val_dice"] else 0.0

    # 5. Fit
    trainer.fit(train_ds, val_ds)

    # 6. Post-training cryptographic verification
    print("\nProtected Checkpoints Post-Run SHA-256 Verification:")
    for p in PROTECTED_CHECKPOINTS:
        h_post = compute_sha256(p)
        h_pre = pre_hashes[str(p)]
        assert h_post == h_pre, f"CRITICAL ERROR: Protected checkpoint {p} was modified!"
        print(f"  {Path(p).name}: MATCH (Bit-identical)")


if __name__ == "__main__":
    main()
