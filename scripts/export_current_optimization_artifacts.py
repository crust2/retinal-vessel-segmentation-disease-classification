"""
Export interim optimization deliverables including comparison CSV,
training history CSV, per-image validation JSON, and visual difference maps.
"""

import os
import sys
import json
import csv
import re
from pathlib import Path

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(r"D:\aiml\retinal_vessel_segmentation")
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.hybrid_model import HybridVesselSegmentationModel
from src.reconstruction import reconstruct_mask, binarize
from src.metrics import pixel_metrics

CKPT_BASE = PROJECT_ROOT / "checkpoints" / "best.pt"
CKPT_EXP_B = PROJECT_ROOT / "checkpoints" / "segmentation_optimization" / "Exp_B_Corrected_Prep" / "best.pt"
VAL_CACHE = PROJECT_ROOT / "data" / "cache" / "DRIVE" / "val"
OUT_DIR = PROJECT_ROOT / "outputs" / "segmentation_optimization"
VIS_DIR = OUT_DIR / "visualizations"
VIS_DIR.mkdir(parents=True, exist_ok=True)

device = torch.device("cpu")

def create_model():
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

def load_val_dataset():
    files = sorted(list(VAL_CACHE.glob("*.pt")))
    return [torch.load(f, weights_only=False) for f in files]

def evaluate(model, val_dataset, threshold=0.50):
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

def main():
    val_dataset = load_val_dataset()
    print(f"Loaded {len(val_dataset)} validation graphs.")

    # 1. Evaluate Exp A (Baseline)
    m_base = create_model()
    m_base.load_state_dict(torch.load(CKPT_BASE, map_location=device))
    agg_a, per_img_a = evaluate(m_base, val_dataset)
    agg_a["experiment"] = "Exp_A_Baseline_Reproduction"
    agg_a["best_epoch"] = 82
    agg_a["total_epochs"] = 100
    agg_a["elapsed_seconds"] = 0.0
    agg_a["checkpoint"] = str(CKPT_BASE)

    # 2. Evaluate Exp B (Corrected Preprocessing)
    m_b = create_model()
    m_b.load_state_dict(torch.load(CKPT_EXP_B, map_location=device))
    agg_b, per_img_b = evaluate(m_b, val_dataset)
    agg_b["experiment"] = "Exp_B_Corrected_Prep"
    agg_b["best_epoch"] = 34
    agg_b["total_epochs"] = 35
    agg_b["elapsed_seconds"] = 3554.0
    agg_b["checkpoint"] = str(CKPT_EXP_B)

    comparison_rows = [agg_a, agg_b]

    # Write experiment_comparison.csv
    comp_csv = OUT_DIR / "experiment_comparison.csv"
    fieldnames = ["experiment", "mean_accuracy", "std_accuracy", "mean_dice", "std_dice", "mean_sensitivity", "std_sensitivity", "mean_specificity", "std_specificity", "mean_precision", "std_precision", "mean_auc", "std_auc", "best_epoch", "total_epochs", "elapsed_seconds", "checkpoint"]
    with open(comp_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in comparison_rows:
            writer.writerow({k: r.get(k, "") for k in fieldnames})
    print(f"Saved: {comp_csv}")

    # Parse Exp B training history from task log
    log_file = PROJECT_ROOT.parent / "Users" / "Sanat" / ".gemini" / "antigravity-ide" / "brain" / "25ae5e4b-4657-41fa-900f-55ec5e18731f" / ".system_generated" / "tasks" / "task-1438.log"
    # Fallback search if path varies
    if not log_file.exists():
        candidates = list(Path(r"C:\Users\Sanat\.gemini\antigravity-ide\brain").glob("**/task-1438.log"))
        if candidates:
            log_file = candidates[0]

    history_rows = []
    if log_file.exists():
        with open(log_file, "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                # Epoch 01/35 | TrainLoss: 0.7822 | ValAcc: 0.8499 | ValDice: 0.5460 | Sens: 0.7408 | Spec: 0.8652 | Prec: 0.4324 | AUC: 0.8710
                m = re.search(r"Epoch (\d+)/(\d+) \| TrainLoss: ([\d.]+) \| ValAcc: ([\d.]+) \| ValDice: ([\d.]+) \| Sens: ([\d.]+) \| Spec: ([\d.]+) \| Prec: ([\d.]+) \| AUC: ([\d.]+)", line)
                if m:
                    ep = int(m.group(1))
                    tot = int(m.group(2))
                    exp = "Exp_B_Corrected_Prep" if tot == 35 else "Exp_C_Cosine_LR_Tuned"
                    history_rows.append({
                        "experiment": exp,
                        "epoch": ep,
                        "train_loss": float(m.group(3)),
                        "val_accuracy": float(m.group(4)),
                        "val_dice": float(m.group(5)),
                        "val_sensitivity": float(m.group(6)),
                        "val_specificity": float(m.group(7)),
                        "val_precision": float(m.group(8)),
                        "val_auc": float(m.group(9)),
                    })

    hist_csv = OUT_DIR / "training_history.csv"
    with open(hist_csv, "w", newline="") as f:
        h_fields = ["experiment", "epoch", "train_loss", "val_accuracy", "val_dice", "val_sensitivity", "val_specificity", "val_precision", "val_auc"]
        writer = csv.DictWriter(f, fieldnames=h_fields)
        writer.writeheader()
        for r in history_rows:
            writer.writerow(r)
    print(f"Saved: {hist_csv} ({len(history_rows)} epoch records)")

    # Per-image validation json
    per_img_json = OUT_DIR / "per_image_validation_metrics.json"
    with open(per_img_json, "w") as f:
        json.dump({"Exp_A_Baseline": per_img_a, "Exp_B_Corrected_Prep": per_img_b}, f, indent=2)
    print(f"Saved: {per_img_json}")

    # Generate visual difference maps
    threshold = 0.50
    for d in val_dataset:
        stem = Path(d["image_path"]).stem if "image_path" in d else "sample"
        x = d["x"].to(device)
        edge_index = d["edge_index"].to(device)
        pos = d["pos"].to(device)
        with torch.no_grad():
            orig_p = m_base.predict_proba(x, edge_index, pos).cpu().numpy()
            cand_p = m_b.predict_proba(x, edge_index, pos).cpu().numpy()

        orig_pmap = reconstruct_mask(orig_p, d["label_map"])
        cand_pmap = reconstruct_mask(cand_p, d["label_map"])
        cand_bin = binarize(cand_pmap, threshold)
        gt = d["gt_mask"].astype(bool)
        fov = d["fov_mask"].astype(bool)

        fig, axes = plt.subplots(1, 4, figsize=(20, 5))
        axes[0].imshow(gt, cmap="gray")
        axes[0].set_title(f"Ground Truth ({stem})")
        axes[0].axis("off")

        axes[1].imshow(orig_pmap, cmap="magma", vmin=0, vmax=1)
        axes[1].set_title("Baseline (best.pt) Prob")
        axes[1].axis("off")

        axes[2].imshow(cand_pmap, cmap="magma", vmin=0, vmax=1)
        axes[2].set_title("Exp B Corrected Prep Prob")
        axes[2].axis("off")

        diff = np.zeros((gt.shape[0], gt.shape[1], 3), dtype=np.uint8)
        diff[(cand_bin == 1) & (gt == 1) & fov] = [40, 220, 40]   # True Positive: Green
        diff[(cand_bin == 1) & (gt == 0) & fov] = [230, 40, 40]   # False Positive: Red
        diff[(cand_bin == 0) & (gt == 1) & fov] = [40, 100, 240]  # False Negative: Blue
        axes[3].imshow(diff)
        axes[3].set_title("Exp B Error Map (G:TP, R:FP, B:FN)")
        axes[3].axis("off")

        plt.suptitle(f"DRIVE Validation: {stem} (Threshold = {threshold:.2f})", fontsize=14, fontweight="bold")
        plt.tight_layout()
        out_png = VIS_DIR / f"{stem}_Exp_B_comparison.png"
        plt.savefig(out_png, dpi=120)
        plt.close()
        print(f"Generated visualization: {out_png.name}")

if __name__ == "__main__":
    main()
