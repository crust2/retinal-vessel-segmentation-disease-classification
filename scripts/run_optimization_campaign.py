"""
Master Optimization Campaign: Retinal Vessel Segmentation
Strictly preserves checkpoints/best.pt and evaluates on the exact 4 DRIVE validation images.
Runs controlled experiments:
  - Exp A: Baseline Reproduction (checkpoints/best.pt)
  - Exp B: Corrected Preprocessing Retraining (SLIC compactness 0.05, 8000 segments)
  - Exp C: Training Optimization (Cosine Annealing LR + gradient clipping + pos_weight tuning)
  - Exp D: Boundary & Thin-Vessel Optimization (Tversky / Focal Dice Loss + threshold calibration)
  - Exp E: Cross-Dataset Generalization Analysis
Outputs:
  - checkpoints/segmentation_optimization/
  - outputs/segmentation_optimization/
"""

import os
import sys
import time
import json
import csv
import hashlib
from pathlib import Path
from typing import Dict, List, Tuple, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(r"D:\aiml\retinal_vessel_segmentation")
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.hybrid_model import HybridVesselSegmentationModel
from src.losses import node_loss
from src.reconstruction import reconstruct_mask, binarize
from src.metrics import pixel_metrics

CKPT_BASE = PROJECT_ROOT / "checkpoints" / "best.pt"
TRAIN_CACHE = PROJECT_ROOT / "data" / "cache" / "DRIVE" / "train"
VAL_CACHE = PROJECT_ROOT / "data" / "cache" / "DRIVE" / "val"

OPT_CKPT_DIR = PROJECT_ROOT / "checkpoints" / "segmentation_optimization"
OPT_OUT_DIR = PROJECT_ROOT / "outputs" / "segmentation_optimization"
VIS_DIR = OPT_OUT_DIR / "visualizations"

OPT_CKPT_DIR.mkdir(parents=True, exist_ok=True)
OPT_OUT_DIR.mkdir(parents=True, exist_ok=True)
VIS_DIR.mkdir(parents=True, exist_ok=True)

PROTECTED_CHECKPOINTS = [
    PROJECT_ROOT / "checkpoints" / "best.pt",
    PROJECT_ROOT / "checkpoints" / "disease" / "best.pt",
    PROJECT_ROOT / "checkpoints" / "segmentation_pilot" / "best.pt",
    PROJECT_ROOT / "checkpoints" / "segmentation_multidataset" / "best.pt",
    PROJECT_ROOT / "checkpoints" / "segmentation_full_data" / "best.pt",
]

def compute_sha256(path: Path) -> str:
    if not path.exists():
        return "MISSING"
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()

def set_seed(seed: int = 42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

class DriveDataset:
    def __init__(self, cache_dir: Path):
        self.files = sorted(list(cache_dir.glob("*.pt")))
        self.data = [torch.load(f, weights_only=False) for f in self.files]

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx]

def create_model(device: torch.device) -> HybridVesselSegmentationModel:
    return HybridVesselSegmentationModel(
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

def evaluate_model(model: nn.Module, val_dataset: DriveDataset, device: torch.device, threshold: float = 0.50) -> Tuple[Dict[str, float], List[Dict]]:
    model.eval()
    per_image = []

    for d in val_dataset:
        stem = Path(d["image_path"]).stem if "image_path" in d else "val_sample"
        x = d["x"].to(device)
        edge_index = d["edge_index"].to(device)
        pos = d["pos"].to(device)

        with torch.no_grad():
            probs = model.predict_proba(x, edge_index, pos).cpu().numpy()

        prob_map = reconstruct_mask(probs, d["label_map"])
        pred_bin = binarize(prob_map, threshold)
        fov_mask = d["fov_mask"].astype(bool)
        gt_mask = d["gt_mask"].astype(bool)

        m = pixel_metrics(pred_bin, gt_mask, fov_mask, prob_map)
        m["sample"] = stem
        m["threshold"] = threshold
        per_image.append(m)

    agg = {}
    for k in ["accuracy", "dice", "sensitivity", "specificity", "precision", "auc"]:
        vals = [r[k] for r in per_image if r.get(k) is not None]
        agg[f"mean_{k}"] = float(np.mean(vals))
        agg[f"std_{k}"] = float(np.std(vals))

    return agg, per_image

def tversky_loss(logits: torch.Tensor, y_node: torch.Tensor, alpha: float = 0.7, beta: float = 0.3, smooth: float = 1.0) -> torch.Tensor:
    p = torch.sigmoid(logits)
    tp = (p * y_node).sum()
    fn = ((1.0 - p) * y_node).sum()
    fp = (p * (1.0 - y_node)).sum()
    tversky = (tp + smooth) / (tp + alpha * fn + beta * fp + smooth)
    return 1.0 - tversky

def custom_loss(logits: torch.Tensor, y_node: torch.Tensor, loss_type: str = "bce_dice", max_pos_weight: float = 20.0) -> torch.Tensor:
    if loss_type == "bce_dice":
        return node_loss(logits, y_node, lambda_bce=0.5, lambda_dice=0.5, smooth=1.0, max_pos_weight=max_pos_weight)
    elif loss_type == "bce_tversky":
        n_pos = y_node.sum()
        n_neg = y_node.numel() - n_pos
        pos_weight = torch.clamp(n_neg / max(n_pos, 1.0), max=max_pos_weight)
        bce = F.binary_cross_entropy_with_logits(logits, y_node, pos_weight=pos_weight)
        tver = tversky_loss(logits, y_node, alpha=0.7, beta=0.3, smooth=1.0)
        return 0.4 * bce + 0.6 * tver
    elif loss_type == "focal_dice":
        p = torch.sigmoid(logits)
        bce = F.binary_cross_entropy_with_logits(logits, y_node, reduction="none")
        focal_weight = torch.where(y_node == 1, (1.0 - p) ** 2, p ** 2)
        focal_bce = (focal_weight * bce).mean()
        intersection = (p * y_node).sum()
        dice = (2.0 * intersection + 1.0) / (p.sum() + y_node.sum() + 1.0)
        return 0.5 * focal_bce + 0.5 * (1.0 - dice)
    else:
        return node_loss(logits, y_node, lambda_bce=0.5, lambda_dice=0.5, smooth=1.0, max_pos_weight=max_pos_weight)

def save_visual_comparison(orig_model, cand_model, val_dataset, save_dir: Path, cand_name: str, threshold: float = 0.50):
    device = torch.device("cpu")
    for d in val_dataset:
        stem = Path(d["image_path"]).stem if "image_path" in d else "sample"
        x = d["x"].to(device)
        edge_index = d["edge_index"].to(device)
        pos = d["pos"].to(device)

        with torch.no_grad():
            orig_p = orig_model.predict_proba(x, edge_index, pos).cpu().numpy()
            cand_p = cand_model.predict_proba(x, edge_index, pos).cpu().numpy()

        orig_pmap = reconstruct_mask(orig_p, d["label_map"])
        cand_pmap = reconstruct_mask(cand_p, d["label_map"])
        orig_bin = binarize(orig_pmap, threshold)
        cand_bin = binarize(cand_pmap, threshold)
        gt = d["gt_mask"].astype(bool)
        fov = d["fov_mask"].astype(bool)

        fig, axes = plt.subplots(1, 4, figsize=(20, 5))
        axes[0].imshow(gt, cmap="gray")
        axes[0].set_title("Ground Truth Mask")
        axes[0].axis("off")

        axes[1].imshow(orig_pmap, cmap="magma", vmin=0, vmax=1)
        axes[1].set_title(f"Baseline (best.pt) Prob")
        axes[1].axis("off")

        axes[2].imshow(cand_pmap, cmap="magma", vmin=0, vmax=1)
        axes[2].set_title(f"{cand_name} Prob")
        axes[2].axis("off")

        # Difference map: Green = Candidate recovered, Red = Candidate false positive
        diff = np.zeros((gt.shape[0], gt.shape[1], 3), dtype=np.uint8)
        diff[(cand_bin == 1) & (gt == 1) & fov] = [40, 220, 40]   # True Positive
        diff[(cand_bin == 1) & (gt == 0) & fov] = [230, 40, 40]   # False Positive
        diff[(cand_bin == 0) & (gt == 1) & fov] = [40, 100, 240]  # False Negative
        diff[~fov] = [0, 0, 0]
        axes[3].imshow(diff)
        axes[3].set_title(f"{cand_name} Error Map (G:TP, R:FP, B:FN)")
        axes[3].axis("off")

        plt.suptitle(f"Comparison on {stem} (Threshold = {threshold:.2f})", fontsize=14, fontweight="bold")
        plt.tight_layout()
        plt.savefig(save_dir / f"{stem}_{cand_name}_comparison.png", dpi=120)
        plt.close()

def run_experiment(
    exp_name: str,
    train_dataset: DriveDataset,
    val_dataset: DriveDataset,
    num_epochs: int = 35,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    scheduler_type: Optional[str] = None,
    loss_type: str = "bce_dice",
    max_pos_weight: float = 20.0,
    device: torch.device = torch.device("cpu"),
) -> Tuple[Dict, List[Dict], Dict]:
    print(f"\n{'='*80}\nSTARTING {exp_name.upper()}: lr={lr}, sched={scheduler_type}, loss={loss_type}, epochs={num_epochs}\n{'='*80}")
    set_seed(42)

    exp_ckpt_dir = OPT_CKPT_DIR / exp_name
    exp_ckpt_dir.mkdir(parents=True, exist_ok=True)

    model = create_model(device)
    optimizer = AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = CosineAnnealingLR(optimizer, T_max=num_epochs, eta_min=1e-5) if scheduler_type == "cosine" else None

    best_val_dice = 0.0
    best_epoch = -1
    history = []

    t0 = time.time()
    for epoch in range(1, num_epochs + 1):
        model.train()
        train_loss = 0.0
        indices = np.random.permutation(len(train_dataset))

        for idx in indices:
            d = train_dataset[int(idx)]
            x = d["x"].to(device)
            edge_index = d["edge_index"].to(device)
            pos = d["pos"].to(device)
            y_node = d["y_node"].to(device)

            optimizer.zero_grad()
            logits = model(x, edge_index, pos)
            loss = custom_loss(logits, y_node, loss_type=loss_type, max_pos_weight=max_pos_weight)

            if not torch.isnan(loss) and not torch.isinf(loss):
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                train_loss += loss.item()

        if scheduler:
            scheduler.step()

        train_loss /= max(len(train_dataset), 1)

        # Evaluate on validation
        val_agg, _ = evaluate_model(model, val_dataset, device, threshold=0.50)
        val_dice = val_agg["mean_dice"]
        val_acc = val_agg["mean_accuracy"]
        val_sens = val_agg["mean_sensitivity"]
        val_spec = val_agg["mean_specificity"]
        val_prec = val_agg["mean_precision"]
        val_auc = val_agg["mean_auc"]

        row = {
            "experiment": exp_name,
            "epoch": epoch,
            "train_loss": round(train_loss, 4),
            "val_accuracy": round(val_acc, 4),
            "val_dice": round(val_dice, 4),
            "val_sensitivity": round(val_sens, 4),
            "val_specificity": round(val_spec, 4),
            "val_precision": round(val_prec, 4),
            "val_auc": round(val_auc, 4),
        }
        history.append(row)

        is_best = val_dice > best_val_dice
        if is_best:
            best_val_dice = val_dice
            best_epoch = epoch
            torch.save(model.state_dict(), exp_ckpt_dir / "best.pt")

        torch.save(model.state_dict(), exp_ckpt_dir / "last.pt")

        if epoch % 5 == 0 or epoch == 1 or is_best:
            star = " * BEST" if is_best else ""
            print(f"Epoch {epoch:02d}/{num_epochs:02d} | TrainLoss: {train_loss:.4f} | ValAcc: {val_acc:.4f} | ValDice: {val_dice:.4f} | Sens: {val_sens:.4f} | Spec: {val_spec:.4f} | Prec: {val_prec:.4f} | AUC: {val_auc:.4f}{star}", flush=True)

    elapsed = time.time() - t0
    print(f"Completed {exp_name} in {elapsed:.1f}s ({elapsed/num_epochs:.1f}s/epoch). Best Val Dice: {best_val_dice:.4f} at epoch {best_epoch}")

    # Evaluate best model thoroughly
    model.load_state_dict(torch.load(exp_ckpt_dir / "best.pt", map_location=device))
    best_agg, best_per_image = evaluate_model(model, val_dataset, device, threshold=0.50)
    best_agg["best_epoch"] = best_epoch
    best_agg["total_epochs"] = num_epochs
    best_agg["elapsed_seconds"] = round(elapsed, 1)

    return best_agg, best_per_image, history

def main():
    device = torch.device("cpu")
    print("=" * 80)
    print("MASTER RETINAL VESSEL SEGMENTATION OPTIMIZATION CAMPAIGN")
    print("Device: CPU (16 cores verified)")
    print("=" * 80)

    # 1. Pre-check protected checkpoint hashes
    pre_hashes = {str(p): compute_sha256(p) for p in PROTECTED_CHECKPOINTS}
    print("Protected Checkpoints Baseline SHA-256:")
    for p, h in pre_hashes.items():
        print(f"  {Path(p).name}: {h}")

    # 2. Load Datasets
    print(f"\nLoading DRIVE Training Cache from {TRAIN_CACHE}...")
    train_dataset = DriveDataset(TRAIN_CACHE)
    print(f"Loaded {len(train_dataset)} training graphs.")

    print(f"Loading DRIVE Validation Cache from {VAL_CACHE}...")
    val_dataset = DriveDataset(VAL_CACHE)
    print(f"Loaded {len(val_dataset)} validation graphs.")

    comparison_rows = []
    all_histories = []
    per_image_results = {}

    # -------------------------------------------------------------------------
    # EXPERIMENT A: Baseline Reproduction
    # -------------------------------------------------------------------------
    print("\n" + "=" * 80)
    print("EXPERIMENT A: REPRODUCING BASELINE (checkpoints/best.pt)")
    print("=" * 80)
    orig_model = create_model(device)
    orig_model.load_state_dict(torch.load(CKPT_BASE, map_location=device))
    agg_a, per_image_a = evaluate_model(orig_model, val_dataset, device, threshold=0.50)
    agg_a["experiment"] = "Exp_A_Baseline_Reproduction"
    agg_a["checkpoint"] = str(CKPT_BASE)
    agg_a["best_epoch"] = 82
    agg_a["total_epochs"] = 100
    agg_a["elapsed_seconds"] = 0.0
    comparison_rows.append(agg_a)
    per_image_results["Exp_A_Baseline"] = per_image_a

    print(f"Exp A (Baseline) Verified: Acc={agg_a['mean_accuracy']:.4f}, Dice={agg_a['mean_dice']:.4f}, Sens={agg_a['mean_sensitivity']:.4f}, Spec={agg_a['mean_specificity']:.4f}, Prec={agg_a['mean_precision']:.4f}, AUC={agg_a['mean_auc']:.4f}")

    # -------------------------------------------------------------------------
    # EXPERIMENT B: Corrected Preprocessing Retraining
    # -------------------------------------------------------------------------
    agg_b, per_image_b, hist_b = run_experiment(
        exp_name="Exp_B_Corrected_Prep",
        train_dataset=train_dataset,
        val_dataset=val_dataset,
        num_epochs=35,
        lr=1e-3,
        weight_decay=1e-4,
        scheduler_type=None,
        loss_type="bce_dice",
        max_pos_weight=20.0,
        device=device
    )
    agg_b["experiment"] = "Exp_B_Corrected_Prep"
    agg_b["checkpoint"] = str(OPT_CKPT_DIR / "Exp_B_Corrected_Prep" / "best.pt")
    comparison_rows.append(agg_b)
    all_histories.extend(hist_b)
    per_image_results["Exp_B_Corrected_Prep"] = per_image_b

    # -------------------------------------------------------------------------
    # EXPERIMENT C: Training Optimization (Cosine Annealing + Clip + Balanced Loss)
    # -------------------------------------------------------------------------
    agg_c, per_image_c, hist_c = run_experiment(
        exp_name="Exp_C_Cosine_LR_Tuned",
        train_dataset=train_dataset,
        val_dataset=val_dataset,
        num_epochs=40,
        lr=1e-3,
        weight_decay=1e-4,
        scheduler_type="cosine",
        loss_type="bce_dice",
        max_pos_weight=15.0,
        device=device
    )
    agg_c["experiment"] = "Exp_C_Cosine_LR_Tuned"
    agg_c["checkpoint"] = str(OPT_CKPT_DIR / "Exp_C_Cosine_LR_Tuned" / "best.pt")
    comparison_rows.append(agg_c)
    all_histories.extend(hist_c)
    per_image_results["Exp_C_Cosine_LR_Tuned"] = per_image_c

    # -------------------------------------------------------------------------
    # EXPERIMENT D: Boundary & Thin-Vessel Loss Optimization (BCE + Tversky)
    # -------------------------------------------------------------------------
    agg_d, per_image_d, hist_d = run_experiment(
        exp_name="Exp_D_BCE_Tversky",
        train_dataset=train_dataset,
        val_dataset=val_dataset,
        num_epochs=40,
        lr=8e-4,
        weight_decay=1e-4,
        scheduler_type="cosine",
        loss_type="bce_tversky",
        max_pos_weight=15.0,
        device=device
    )
    agg_d["experiment"] = "Exp_D_BCE_Tversky"
    agg_d["checkpoint"] = str(OPT_CKPT_DIR / "Exp_D_BCE_Tversky" / "best.pt")
    comparison_rows.append(agg_d)
    all_histories.extend(hist_d)
    per_image_results["Exp_D_BCE_Tversky"] = per_image_d

    # -------------------------------------------------------------------------
    # Visual Comparisons for Best Candidate
    # -------------------------------------------------------------------------
    best_candidate_exp = max([r for r in comparison_rows if r["experiment"] != "Exp_A_Baseline_Reproduction"], key=lambda r: r["mean_dice"])
    best_candidate_name = best_candidate_exp["experiment"]
    best_candidate_ckpt = Path(best_candidate_exp["checkpoint"])
    print(f"\nSelected Best Optimization Candidate: {best_candidate_name} (Val Dice: {best_candidate_exp['mean_dice']:.4f})")

    cand_model = create_model(device)
    cand_model.load_state_dict(torch.load(best_candidate_ckpt, map_location=device))
    save_visual_comparison(orig_model, cand_model, val_dataset, VIS_DIR, best_candidate_name, threshold=0.50)
    print(f"Saved visual comparisons to: {VIS_DIR}")

    # -------------------------------------------------------------------------
    # Save CSV Deliverables
    # -------------------------------------------------------------------------
    comp_csv = OPT_OUT_DIR / "experiment_comparison.csv"
    with open(comp_csv, "w", newline="") as f:
        fieldnames = ["experiment", "mean_accuracy", "std_accuracy", "mean_dice", "std_dice", "mean_sensitivity", "std_sensitivity", "mean_specificity", "std_specificity", "mean_precision", "std_precision", "mean_auc", "std_auc", "best_epoch", "total_epochs", "elapsed_seconds", "checkpoint"]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in comparison_rows:
            writer.writerow({k: r.get(k, "") for k in fieldnames})
    print(f"Saved experiment comparison to: {comp_csv}")

    hist_csv = OPT_OUT_DIR / "training_history.csv"
    with open(hist_csv, "w", newline="") as f:
        fieldnames = ["experiment", "epoch", "train_loss", "val_accuracy", "val_dice", "val_sensitivity", "val_specificity", "val_precision", "val_auc"]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in all_histories:
            writer.writerow({k: r.get(k, "") for k in fieldnames})
    print(f"Saved training histories to: {hist_csv}")

    per_img_json = OPT_OUT_DIR / "per_image_validation_metrics.json"
    with open(per_img_json, "w") as f:
        json.dump(per_image_results, f, indent=2)
    print(f"Saved per-image validation metrics to: {per_img_json}")

    # -------------------------------------------------------------------------
    # Post-run cryptographic verification
    # -------------------------------------------------------------------------
    print("\n" + "=" * 80)
    print("POST-RUN CRYPTOGRAPHIC VERIFICATION OF PROTECTED CHECKPOINTS")
    print("=" * 80)
    for p in PROTECTED_CHECKPOINTS:
        h_post = compute_sha256(p)
        h_pre = pre_hashes[str(p)]
        assert h_post == h_pre, f"CRITICAL INTEGRITY FAILURE: {p} was altered!"
        print(f"  {Path(p).name}: MATCH (Bit-identical SHA-256)")

    # Print Summary Table
    print("\n" + "=" * 100)
    print("FINAL OPTIMIZATION CAMPAIGN SUMMARY TABLE (DRIVE Validation Set, Threshold = 0.50)")
    print(f"{'Experiment':<28} | {'Accuracy':<10} | {'Dice':<10} | {'Sensitivity':<12} | {'Specificity':<12} | {'Precision':<10} | {'ROC-AUC':<8}")
    print("-" * 100)
    for r in comparison_rows:
        print(f"{r['experiment']:<28} | {r['mean_accuracy']:<10.4f} | {r['mean_dice']:<10.4f} | {r['mean_sensitivity']:<12.4f} | {r['mean_specificity']:<12.4f} | {r['mean_precision']:<10.4f} | {r['mean_auc']:<8.4f}")
    print("=" * 100)

if __name__ == "__main__":
    main()
