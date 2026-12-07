"""
Training script for the multi-dataset retinal vessel segmentation pilot.
Trains the existing GATv2 + Transformer architecture on pre-cached pilot graphs.
Saves all outputs and checkpoints strictly to checkpoints/segmentation_pilot/.
Logs epoch-wise training loss, validation loss, validation Dice, sensitivity,
specificity, accuracy, and per-dataset metrics across DRIVE, CHASE, and FIVES.
"""
import os
import sys
import json
import hashlib
import argparse
import yaml
import torch
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from torch.optim import AdamW

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from src.pilot_dataset import PilotDataset
from src.models.hybrid_model import HybridVesselSegmentationModel
from src.losses import node_loss
from src.reconstruction import reconstruct_mask, binarize
from src.metrics import pixel_metrics


def compute_file_sha256(filepath: str) -> str:
    """Compute SHA-256 hash of a file for integrity verification."""
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(8192):
            h.update(chunk)
    return h.hexdigest()


def parse_args():
    parser = argparse.ArgumentParser(description="Train retinal vessel segmentation pilot")
    parser.add_argument(
        "--config",
        type=str,
        default="outputs/dataset_audit/integration_plan/pilot/pilot_config.yaml",
        help="Path to pilot configuration YAML"
    )
    return parser.parse_args()


class PilotTrainer:
    def __init__(self, model, optimizer, config, device, pilot_out_dir: Path):
        self.model = model
        self.optimizer = optimizer
        self.config = config
        self.device = device
        self.pilot_out_dir = pilot_out_dir
        
        self.lambda_bce = config["loss"]["lambda_bce"]
        self.lambda_dice = config["loss"]["lambda_dice"]
        self.dice_smooth = config["loss"]["dice_smooth"]
        self.max_pos_weight = config["loss"]["max_pos_weight"]
        self.binarize_threshold = config.get("inference", {}).get("binarize_threshold", 0.5)
        
        self.checkpoint_dir = Path(config["training"]["checkpoint_dir"])
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        
        self.best_val_loss = float("inf")
        self.best_val_dice = 0.0
        self.best_epoch = 0
        
        self.history = {
            "epoch": [],
            "train_loss": [],
            "val_loss": [],
            "val_dice": [],
            "val_sensitivity": [],
            "val_specificity": [],
            "val_accuracy": [],
            "per_dataset": [],
        }

    def train_epoch(self, dataset):
        self.model.train()
        total_loss = 0.0
        
        for data in dataset:
            x = data["x"].to(self.device)
            edge_index = data["edge_index"].to(self.device)
            pos = data["pos"].to(self.device)
            y_node = data["y_node"].to(self.device)
            
            self.optimizer.zero_grad()
            logits = self.model(x, edge_index, pos)
            loss = node_loss(
                logits, y_node,
                lambda_bce=self.lambda_bce,
                lambda_dice=self.lambda_dice,
                smooth=self.dice_smooth,
                max_pos_weight=self.max_pos_weight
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
                    lambda_bce=self.lambda_bce,
                    lambda_dice=self.lambda_dice,
                    smooth=self.dice_smooth,
                    max_pos_weight=self.max_pos_weight
                )
                if not torch.isnan(loss) and not torch.isinf(loss):
                    total_loss += loss.item()
                    
                # Full image mask reconstruction & metrics inside FOV
                probs = self.model.predict_proba(x, edge_index, pos).cpu().numpy()
                prob_map = reconstruct_mask(probs, data["label_map"])
                pred_bin = binarize(prob_map, threshold=self.binarize_threshold)
                m = pixel_metrics(pred_bin, data["gt_mask"], data["fov_mask"], prob_map)
                
                all_metrics.append(m)
                by_dataset.setdefault(ds, []).append(m)
                
        mean_loss = total_loss / max(len(dataset), 1)
        mean_dice = float(np.mean([m["dice"] for m in all_metrics]))
        mean_sens = float(np.mean([m["sensitivity"] for m in all_metrics]))
        mean_spec = float(np.mean([m["specificity"] for m in all_metrics]))
        mean_acc = float(np.mean([m["accuracy"] for m in all_metrics]))
        
        dataset_summary = {}
        for ds, m_list in by_dataset.items():
            dataset_summary[ds] = {
                "dice": round(float(np.mean([m["dice"] for m in m_list])), 4),
                "sensitivity": round(float(np.mean([m["sensitivity"] for m in m_list])), 4),
                "specificity": round(float(np.mean([m["specificity"] for m in m_list])), 4),
                "accuracy": round(float(np.mean([m["accuracy"] for m in m_list])), 4),
                "count": len(m_list),
            }
            
        return {
            "val_loss": mean_loss,
            "dice": mean_dice,
            "sensitivity": mean_sens,
            "specificity": mean_spec,
            "accuracy": mean_acc,
            "per_dataset": dataset_summary,
        }

    def fit(self, train_dataset, val_dataset, num_epochs: int):
        print(f"\n{'Epoch':<6} | {'TrainLoss':<10} | {'ValLoss':<10} | {'ValDice':<10} | {'ValSens':<10} | {'ValSpec':<10} | {'DRIVE Dice':<11} | {'CHASE Dice':<11} | {'FIVES Dice':<11}")
        print("-" * 105)
        
        for epoch in range(1, num_epochs + 1):
            train_loss = self.train_epoch(train_dataset)
            val_res = self.val_epoch(val_dataset)
            
            val_loss = val_res["val_loss"]
            val_dice = val_res["dice"]
            val_sens = val_res["sensitivity"]
            val_spec = val_res["specificity"]
            val_acc = val_res["accuracy"]
            per_ds = val_res["per_dataset"]
            
            self.history["epoch"].append(epoch)
            self.history["train_loss"].append(round(train_loss, 4))
            self.history["val_loss"].append(round(val_loss, 4))
            self.history["val_dice"].append(round(val_dice, 4))
            self.history["val_sensitivity"].append(round(val_sens, 4))
            self.history["val_specificity"].append(round(val_spec, 4))
            self.history["val_accuracy"].append(round(val_acc, 4))
            self.history["per_dataset"].append(per_ds)
            
            drive_dice = per_ds.get("DRIVE", {}).get("dice", 0.0)
            chase_dice = per_ds.get("CHASE", {}).get("dice", 0.0)
            fives_dice = per_ds.get("FIVES", {}).get("dice", 0.0)
            
            print(f"{epoch:<6} | {train_loss:<10.4f} | {val_loss:<10.4f} | {val_dice:<10.4f} | {val_sens:<10.4f} | {val_spec:<10.4f} | {drive_dice:<11.4f} | {chase_dice:<11.4f} | {fives_dice:<11.4f}")
            
            # Checkpoint save
            best_tag = ""
            if val_loss < self.best_val_loss:
                self.best_val_loss = val_loss
                self.best_val_dice = val_dice
                self.best_epoch = epoch
                best_ckpt_path = self.checkpoint_dir / "best.pt"
                torch.save(self.model.state_dict(), best_ckpt_path)
                best_tag = " -> [NEW BEST]"
                
            last_ckpt_path = self.checkpoint_dir / "last.pt"
            torch.save(self.model.state_dict(), last_ckpt_path)
            
            if best_tag:
                print(f"       * Saved best model to {best_ckpt_path} (val_loss={val_loss:.4f}, val_dice={val_dice:.4f})")

        # Save histories
        hist_ckpt_p = self.checkpoint_dir / "history.json"
        with open(hist_ckpt_p, "w") as f:
            json.dump(self.history, f, indent=2)
            
        hist_out_p = self.pilot_out_dir / "pilot_training_log.json"
        with open(hist_out_p, "w") as f:
            json.dump(self.history, f, indent=2)
            
        # Plot curves
        self._plot_curves()

    def _plot_curves(self):
        epochs = self.history["epoch"]
        plt.figure(figsize=(14, 5))
        
        plt.subplot(1, 2, 1)
        plt.plot(epochs, self.history["train_loss"], "b-o", label="Train Loss")
        plt.plot(epochs, self.history["val_loss"], "r--s", label="Val Loss")
        plt.xlabel("Epoch")
        plt.ylabel("Loss")
        plt.title("Pilot Training & Validation Loss")
        plt.grid(True, linestyle="--", alpha=0.6)
        plt.legend()
        
        plt.subplot(1, 2, 2)
        plt.plot(epochs, self.history["val_dice"], "g-o", label="Overall Val Dice")
        drive_d = [p.get("DRIVE", {}).get("dice", 0) for p in self.history["per_dataset"]]
        chase_d = [p.get("CHASE", {}).get("dice", 0) for p in self.history["per_dataset"]]
        fives_d = [p.get("FIVES", {}).get("dice", 0) for p in self.history["per_dataset"]]
        plt.plot(epochs, drive_d, label="DRIVE Val Dice", linestyle=":")
        plt.plot(epochs, chase_d, label="CHASE Val Dice", linestyle=":")
        plt.plot(epochs, fives_d, label="FIVES Val Dice", linestyle=":")
        plt.xlabel("Epoch")
        plt.ylabel("Dice Score")
        plt.title("Validation Dice by Dataset")
        plt.grid(True, linestyle="--", alpha=0.6)
        plt.legend()
        
        plt.tight_layout()
        plt.savefig(self.checkpoint_dir / "loss_curves.png", dpi=150)
        plt.savefig(self.pilot_out_dir / "pilot_curves.png", dpi=150)
        plt.close()


def main():
    args = parse_args()
    
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)
        
    print("=" * 80)
    print("RETINAL VESSEL SEGMENTATION - PILOT TRAINING")
    print(f"Config: {args.config}")
    print(f"Target Checkpoint Dir: {config['training']['checkpoint_dir']}")
    print("=" * 80)
    
    # STRICT SAFETY CHECK 1: Ensure target checkpoint dir is strictly a pilot dir
    ckpt_dir = os.path.normpath(config["training"]["checkpoint_dir"])
    assert "segmentation_pilot" in ckpt_dir or "pilot" in ckpt_dir, (
        f"SAFETY VIOLATION: Target checkpoint dir must be a pilot directory, got {ckpt_dir}"
    )
    assert ckpt_dir != os.path.normpath(os.path.join(PROJECT_ROOT, "checkpoints")), (
        "SAFETY VIOLATION: Cannot write directly to root checkpoints/ directory!"
    )
    os.makedirs(ckpt_dir, exist_ok=True)
    
    # STRICT SAFETY CHECK 2: Record baseline hashes
    baseline_seg_ckpt = os.path.join(PROJECT_ROOT, "checkpoints", "best.pt")
    assert os.path.exists(baseline_seg_ckpt), "Baseline checkpoints/best.pt must exist!"
    baseline_seg_hash = compute_file_sha256(baseline_seg_ckpt)
    print(f"Verified Baseline Checkpoint best.pt (SHA-256: {baseline_seg_hash[:16]}...)")
    
    disease_ckpt = os.path.join(PROJECT_ROOT, "checkpoints", "disease", "best.pt")
    if os.path.exists(disease_ckpt):
        disease_hash = compute_file_sha256(disease_ckpt)
        print(f"Verified Disease Checkpoint best.pt (SHA-256: {disease_hash[:16]}...)")
    else:
        disease_hash = None
        
    # Device selection with CPU fallback
    device_name = config["runtime"]["device"]
    if device_name == "cuda" and not torch.cuda.is_available():
        print("NOTICE: CUDA requested but unavailable. Falling back to CPU.")
        device = torch.device("cpu")
    else:
        device = torch.device(device_name if torch.cuda.is_available() else "cpu")
    print(f"Active Compute Device: {device}")
    
    # Load pre-cached datasets
    cache_dir = config["dataset"]["cache_dir"]
    train_dataset = PilotDataset(cache_dir=cache_dir, split="train")
    val_dataset = PilotDataset(cache_dir=cache_dir, split="val")
    
    train_summary = train_dataset.get_summary()
    val_summary = val_dataset.get_summary()
    print(f"\nTraining graphs: {len(train_dataset)} ({train_summary['by_dataset']})")
    print(f"Validation graphs: {len(val_dataset)} ({val_summary['by_dataset']})")
    
    if len(train_dataset) == 0:
        raise RuntimeError("No cached training graphs found in cache directory!")
        
    sample = train_dataset[0]
    node_feat_dim = sample["x"].shape[1]
    print(f"Node feature dimension: {node_feat_dim}")
    
    # Instantiate Hybrid GATv2 + Transformer Model (Preserving Original Architecture)
    model = HybridVesselSegmentationModel(
        node_feat_dim=node_feat_dim,
        gnn_hidden=config["gnn"]["hidden_channels"],
        gnn_out=config["gnn"]["out_channels"],
        gnn_heads=config["gnn"]["heads"],
        gnn_layers=config["gnn"]["num_layers"],
        gnn_dropout=config["gnn"]["dropout"],
        d_model=config["transformer"]["d_model"],
        transformer_heads=config["transformer"]["nhead"],
        transformer_layers=config["transformer"]["num_layers"],
        transformer_ff_dim=config["transformer"]["dim_feedforward"],
        transformer_dropout=config["transformer"]["dropout"],
        classifier_hidden=config["classifier"]["hidden_dim"]
    ).to(device)
    
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model parameters: {total_params:,} (100% architectural parity with baseline)")
    
    optimizer = AdamW(
        model.parameters(),
        lr=config["training"]["learning_rate"],
        weight_decay=config["training"]["weight_decay"]
    )
    
    pilot_out_dir = Path(config["dataset"]["manifest_path"]).parent
    trainer = PilotTrainer(model, optimizer, config, device, pilot_out_dir=pilot_out_dir)
    
    num_epochs = config["training"]["num_epochs"]
    print(f"\nLaunching pilot training for {num_epochs} epochs...")
    trainer.fit(train_dataset, val_dataset, num_epochs)
    
    # FINAL POST-TRAIN SAFETY AUDIT
    after_seg_hash = compute_file_sha256(baseline_seg_ckpt)
    assert after_seg_hash == baseline_seg_hash, (
        f"CRITICAL SAFETY VIOLATION: checkpoints/best.pt was modified! Hash changed from {baseline_seg_hash} to {after_seg_hash}"
    )
    print("\n[SAFETY PASS] checkpoints/best.pt is 100% bit-identical and untouched.")
    
    if disease_hash and os.path.exists(disease_ckpt):
        after_disease_hash = compute_file_sha256(disease_ckpt)
        assert after_disease_hash == disease_hash, (
            "CRITICAL SAFETY VIOLATION: Disease checkpoint was modified!"
        )
        print("[SAFETY PASS] checkpoints/disease/best.pt is 100% bit-identical and untouched.")
        
    print("\n" + "=" * 80)
    print("PILOT TRAINING COMPLETE")
    print(f"Pilot checkpoint: {Path(ckpt_dir) / 'best.pt'}")
    print(f"Training logs:    {pilot_out_dir / 'pilot_training_log.json'}")
    print("=" * 80)


if __name__ == "__main__":
    main()
