"""
Evaluation script for multi-dataset retinal vessel segmentation.
Evaluates model on internal validation cohort and untouched official/external test sets:
- DRIVE test (20 images)
- CHASE test (8 images)
- HRF test (9 images)
- STARE external benchmark (20 images)
- FIVES test (20 images)

Computes:
- Per-image and dataset-aggregated Dice, Sensitivity, Specificity, Precision, Accuracy, ROC-AUC.
- Threshold sweeps across [0.30, 0.40, 0.50, 0.60, 0.70].
- 4-panel visual overlays (Original, Ground Truth, Prediction, Color-coded Error Map).
- Structured JSON and CSV reports.
"""
import os
import sys
import pandas as pd
import json
import csv
import argparse
from pathlib import Path

import numpy as np
import torch
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(r"D:\aiml\retinal_vessel_segmentation")
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.hybrid_model import HybridVesselSegmentationModel
from src.reconstruction import reconstruct_mask, binarize
from src.metrics import pixel_metrics

CACHE_DIR = PROJECT_ROOT / "data" / "cache" / "multidataset"
OUT_BASE = PROJECT_ROOT / "outputs" / "segmentation_multidataset"


def load_model(ckpt_path: Path, device: torch.device) -> HybridVesselSegmentationModel:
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
    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
    model.eval()
    return model


def create_error_overlay(img: np.ndarray, gt: np.ndarray, pred: np.ndarray, fov: np.ndarray) -> np.ndarray:
    H, W = gt.shape[:2]
    overlay = np.zeros((H, W, 3), dtype=np.uint8)
    if img is not None and img.ndim == 3 and img.shape[:2] == (H, W):
        gray = (0.299 * img[:, :, 0] + 0.587 * img[:, :, 1] + 0.114 * img[:, :, 2]).astype(np.uint8)
        gray = (gray * 0.4).astype(np.uint8)
        overlay = np.stack([gray] * 3, axis=-1)

    tp = (pred == 1) & (gt == 1) & fov
    fp = (pred == 1) & (gt == 0) & fov
    fn = (pred == 0) & (gt == 1) & fov

    overlay[tp] = [40, 220, 40]    # Green: TP
    overlay[fp] = [230, 40, 40]    # Red: FP
    overlay[fn] = [40, 100, 240]   # Blue: FN
    overlay[~fov] = [0, 0, 0]
    return overlay


def save_four_panel_vis(orig_img: np.ndarray, gt_mask: np.ndarray, prob_map: np.ndarray, fov_mask: np.ndarray, save_path: Path, title: str):
    pred_bin = binarize(prob_map, 0.5)
    overlay = create_error_overlay(orig_img, gt_mask, pred_bin, fov_mask)

    fig, axes = plt.subplots(1, 4, figsize=(20, 5))
    if orig_img is not None:
        axes[0].imshow(orig_img)
    axes[0].set_title("Original / Patch RGB")
    axes[0].axis("off")

    axes[1].imshow(gt_mask, cmap="gray")
    axes[1].set_title("Ground Truth Mask")
    axes[1].axis("off")

    axes[2].imshow(prob_map, cmap="magma", vmin=0, vmax=1)
    axes[2].set_title("Prediction Probability")
    axes[2].axis("off")

    axes[3].imshow(overlay)
    axes[3].set_title("Error Map (G:TP, R:FP, B:FN)")
    axes[3].axis("off")

    plt.suptitle(title, fontsize=14, fontweight="bold")
    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=120, bbox_inches="tight")
    plt.close()


def evaluate_split(checkpoint_path: Path, split: str = "val", output_subdir: str = "eval_val", threshold: float = 0.50):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("=" * 80)
    print(f"EVALUATING MODEL ON {split.upper()} SPLIT (Threshold = {threshold:.2f})")
    print(f"Checkpoint: {checkpoint_path}")
    print(f"Device: {device}")
    print("=" * 80)

    model = load_model(checkpoint_path, device)
    split_dir = CACHE_DIR / split
    cache_files = sorted(list(split_dir.glob("*.pt")))
    print(f"Found {len(cache_files)} graph samples in {split_dir}")

    eval_out = OUT_BASE / output_subdir
    vis_dir = eval_out / "visualizations"
    eval_out.mkdir(parents=True, exist_ok=True)
    vis_dir.mkdir(parents=True, exist_ok=True)

    per_image_rows = []
    by_dataset = {}
    thresholds = [0.30, 0.40, 0.50, 0.60, 0.70]
    thresh_results = {th: [] for th in thresholds}

    for idx, path in enumerate(cache_files):
        data = torch.load(path, weights_only=False)
        ds = data["dataset"]
        stem = path.stem
        x = data["x"].to(device)
        edge_index = data["edge_index"].to(device)
        pos = data["pos"].to(device)

        with torch.no_grad():
            probs = model.predict_proba(x, edge_index, pos).cpu().numpy()

        prob_map = reconstruct_mask(probs, data["label_map"])
        gt_mask = data.get("gt_mask")
        fov_mask = data["fov_mask"]
        has_gt = data.get("has_gt", False) and gt_mask is not None

        row = {
            "dataset": ds,
            "sample": stem,
            "has_gt": has_gt,
            "nodes": data["n_nodes"],
        }

        if has_gt:
            # Metrics at operating threshold
            pred_bin = binarize(prob_map, threshold)
            m = pixel_metrics(pred_bin, gt_mask, fov_mask, prob_map)
            row.update({
                "dice": round(m["dice"], 4),
                "iou": round(m.get("iou", m["dice"] / (2 - m["dice"] + 1e-8)), 4),
                "sensitivity": round(m["sensitivity"], 4),
                "specificity": round(m["specificity"], 4),
                "precision": round(m["precision"], 4),
                "accuracy": round(m["accuracy"], 4),
                "auc": round(m["auc"], 4) if m.get("auc") is not None else None,
            })
            by_dataset.setdefault(ds, []).append(row)

            # Threshold sweep (without recomputing continuous AUC for speed)
            for th in thresholds:
                pred_th = binarize(prob_map, th)
                m_th = pixel_metrics(pred_th, gt_mask, fov_mask, None)
                thresh_results[th].append({
                    "dataset": ds,
                    "sample": stem,
                    "threshold": th,
                    "dice": m_th["dice"],
                    "sensitivity": m_th["sensitivity"],
                    "specificity": m_th["specificity"],
                })

            # Save visualization for first 2 samples per dataset
            sample_idx_in_ds = len([r for r in per_image_rows if r["dataset"] == ds])
            if sample_idx_in_ds < 2:
                vis_path = vis_dir / ds / f"{stem}_overlay.png"
                save_four_panel_vis(
                    data.get("original_image"), gt_mask, prob_map, fov_mask,
                    vis_path, f"{ds} - {stem} (Dice={m['dice']:.4f}, Sens={m['sensitivity']:.4f})"
                )
        else:
            # For unannotated test sets (e.g. DRIVE test)
            pred_bin = binarize(prob_map, 0.5)
            fg_ratio = float((pred_bin & fov_mask).sum() / max(fov_mask.sum(), 1))
            row.update({
                "dice": None,
                "sensitivity": None,
                "specificity": None,
                "precision": None,
                "accuracy": None,
                "auc": None,
                "vessel_fraction": round(fg_ratio, 4)
            })
            by_dataset.setdefault(ds, []).append(row)

        per_image_rows.append(row)
        if (idx + 1) % 5 == 0 or (idx + 1) == len(cache_files):
            print(f"Evaluated [{idx+1:02d}/{len(cache_files):02d}] {ds:<6} {stem}")

    # Summary table per dataset
    summary = {}
    print("\n" + "=" * 80)
    print(f"SUMMARY FOR {split.upper()} (Threshold = 0.50)")
    print(f"{'Dataset':<10} | {'Count':<6} | {'Dice':<8} | {'Sensitivity':<12} | {'Specificity':<12} | {'AUC':<8}")
    print("-" * 80)

    for ds, r_list in sorted(by_dataset.items()):
        gt_rows = [r for r in r_list if r["dice"] is not None]
        if gt_rows:
            avg_dice = float(np.mean([r["dice"] for r in gt_rows]))
            avg_iou = float(np.mean([r["iou"] for r in gt_rows]))
            avg_sens = float(np.mean([r["sensitivity"] for r in gt_rows]))
            avg_spec = float(np.mean([r["specificity"] for r in gt_rows]))
            avg_prec = float(np.mean([r["precision"] for r in gt_rows]))
            avg_acc = float(np.mean([r["accuracy"] for r in gt_rows]))
            aucs = [r["auc"] for r in gt_rows if r["auc"] is not None]
            avg_auc = float(np.mean(aucs)) if aucs else None
            summary[ds] = {
                "count": len(gt_rows),
                "dice": round(avg_dice, 4),
                "iou": round(avg_iou, 4),
                "sensitivity": round(avg_sens, 4),
                "specificity": round(avg_spec, 4),
                "precision": round(avg_prec, 4),
                "accuracy": round(avg_acc, 4),
                "auc": round(avg_auc, 4) if avg_auc is not None else None,
            }
            auc_str = f"{avg_auc:.4f}" if avg_auc is not None else "N/A"
            print(f"{ds:<10} | {len(gt_rows):<6} | {avg_dice:<8.4f} | {avg_iou:<8.4f} | {avg_sens:<12.4f} | {avg_spec:<12.4f} | {auc_str:<8}")
        else:
            summary[ds] = {"count": len(r_list), "notes": "No ground-truth vessel masks"}
            print(f"{ds:<10} | {len(r_list):<6} | N/A (FOV evaluation only)")

    # Macro averages across all annotated samples
    all_gt = [r for r in per_image_rows if r["dice"] is not None]
    if all_gt:
        macro_dice = float(np.mean([r["dice"] for r in all_gt]))
        macro_iou = float(np.mean([r["iou"] for r in all_gt]))
        macro_sens = float(np.mean([r["sensitivity"] for r in all_gt]))
        macro_spec = float(np.mean([r["specificity"] for r in all_gt]))
        macro_prec = float(np.mean([r["precision"] for r in all_gt]))
        macro_acc = float(np.mean([r["accuracy"] for r in all_gt]))
        all_aucs = [r["auc"] for r in all_gt if r["auc"] is not None]
        macro_auc = float(np.mean(all_aucs)) if all_aucs else None
        summary["MACRO_OVERALL"] = {
            "count": len(all_gt),
            "dice": round(macro_dice, 4),
            "iou": round(macro_iou, 4),
            "sensitivity": round(macro_sens, 4),
            "specificity": round(macro_spec, 4),
            "precision": round(macro_prec, 4),
            "accuracy": round(macro_acc, 4),
            "auc": round(macro_auc, 4) if macro_auc is not None else None,
        }
        auc_str = f"{macro_auc:.4f}" if macro_auc is not None else "N/A"
        print("-" * 80)
        print(f"{'OVERALL':<10} | {len(all_gt):<6} | {macro_dice:<8.4f} | {macro_sens:<12.4f} | {macro_spec:<12.4f} | {auc_str:<8}")
    print("=" * 80)

    # Save CSV and JSON
    fieldnames = ["dataset", "sample", "has_gt", "nodes", "dice", "iou", "sensitivity", "specificity", "precision", "accuracy", "auc", "vessel_fraction"]
    with open(eval_out / "per_image_metrics.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(per_image_rows)

    with open(eval_out / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    # Threshold sensitivity summary
    thresh_summary = []
    for th in thresholds:
        th_list = thresh_results[th]
        if th_list:
            thresh_summary.append({
                "threshold": th,
                "mean_dice": round(float(np.mean([x["dice"] for x in th_list])), 4),
                "mean_sensitivity": round(float(np.mean([x["sensitivity"] for x in th_list])), 4),
                "mean_specificity": round(float(np.mean([x["specificity"] for x in th_list])), 4),
            })
    with open(eval_out / "threshold_sweep.json", "w") as f:
        json.dump(thresh_summary, f, indent=2)

    print(f"\nSaved evaluation outputs to: {eval_out}")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, default="checkpoints/segmentation_multidataset/best.pt")
    parser.add_argument("--split", type=str, default="val")
    parser.add_argument("--output-subdir", type=str, default="eval_val")
    parser.add_argument("--threshold", type=float, default=0.50)
    args = parser.parse_args()

    evaluate_split(
        checkpoint_path=Path(args.checkpoint),
        split=args.split,
        output_subdir=args.output_subdir,
        threshold=args.threshold
    )
