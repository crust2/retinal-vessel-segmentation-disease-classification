"""
Audit script: Side-by-side comparison of checkpoints/best.pt vs checkpoints/segmentation_full_data/best.pt
Evaluates on the exact same 4 DRIVE validation images: 37, 38, 39, 40.
Uses identical preprocessing, FOV masks, ground truth masks, and fixed threshold 0.50.
"""

import os
import sys
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

PROJECT_ROOT = Path(r"D:\aiml\retinal_vessel_segmentation")
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.hybrid_model import HybridVesselSegmentationModel
from src.reconstruction import reconstruct_mask, binarize
from src.metrics import pixel_metrics

CKPT_ORIG = PROJECT_ROOT / "checkpoints" / "best.pt"
CKPT_FULL = PROJECT_ROOT / "checkpoints" / "segmentation_full_data" / "best.pt"
CKPT_MULTI = PROJECT_ROOT / "checkpoints" / "segmentation_multidataset" / "best.pt"

ORIG_CACHE_DIR = PROJECT_ROOT / "data" / "cache" / "DRIVE" / "val"
FULL_CACHE_DIR = PROJECT_ROOT / "data" / "cache" / "segmentation_full_data" / "val"

OUT_DIR = PROJECT_ROOT / "outputs" / "checkpoint_comparison"
OUT_DIR.mkdir(parents=True, exist_ok=True)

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
    state = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(state)
    model.eval()
    return model

def evaluate_on_cache(model, cache_files, device, threshold=0.50):
    results = []
    for f in cache_files:
        d = torch.load(f, weights_only=False)
        stem = f.stem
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
        results.append(m)
    return results

def aggregate(results):
    agg = {}
    for k in ["dice", "sensitivity", "specificity", "accuracy", "precision", "auc"]:
        vals = [r[k] for r in results if r.get(k) is not None]
        agg[f"mean_{k}"] = float(np.mean(vals))
        agg[f"std_{k}"] = float(np.std(vals))
    return agg

def main():
    device = torch.device("cpu")
    print("=" * 90)
    print("SIDE-BY-SIDE EVALUATION ON EXACT ORIGINAL DRIVE VALIDATION SET")
    print("=" * 90)

    model_orig = load_model(CKPT_ORIG, device)
    model_full = load_model(CKPT_FULL, device)
    model_multi = load_model(CKPT_MULTI, device) if CKPT_MULTI.exists() else None

    # 1. Evaluate on original DRIVE cache files (data/cache/DRIVE/val/*.pt)
    orig_files = sorted(list(ORIG_CACHE_DIR.glob("*.pt")))
    print(f"\n1. Evaluation on Original DRIVE Validation Cache ({len(orig_files)} samples):")
    for f in orig_files:
        print(f"   - {f.name}")

    res_orig_on_orig_cache = evaluate_on_cache(model_orig, orig_files, device, threshold=0.50)
    res_full_on_orig_cache = evaluate_on_cache(model_full, orig_files, device, threshold=0.50)
    res_multi_on_orig_cache = evaluate_on_cache(model_multi, orig_files, device, threshold=0.50) if model_multi else None

    agg_orig_on_orig = aggregate(res_orig_on_orig_cache)
    agg_full_on_orig = aggregate(res_full_on_orig_cache)
    agg_multi_on_orig = aggregate(res_multi_on_orig_cache) if res_multi_on_orig_cache else None

    # 2. Evaluate on full-data DRIVE cache files (data/cache/segmentation_full_data/val/DRIVE_*.pt)
    full_files = sorted(list(FULL_CACHE_DIR.glob("DRIVE_*.pt")))
    print(f"\n2. Evaluation on Full-Data DRIVE Validation Cache ({len(full_files)} samples):")
    for f in full_files:
        print(f"   - {f.name}")

    res_orig_on_full_cache = evaluate_on_cache(model_orig, full_files, device, threshold=0.50)
    res_full_on_full_cache = evaluate_on_cache(model_full, full_files, device, threshold=0.50)
    res_multi_on_full_cache = evaluate_on_cache(model_multi, full_files, device, threshold=0.50) if model_multi else None

    agg_orig_on_full = aggregate(res_orig_on_full_cache)
    agg_full_on_full = aggregate(res_full_on_full_cache)
    agg_multi_on_full = aggregate(res_multi_on_full_cache) if res_multi_on_full_cache else None

    # Print Side-by-Side Comparison Tables
    print("\n" + "=" * 90)
    print("TABLE A: Evaluation on ORIGINAL DRIVE Cache (Exactly matching original baseline)")
    print(f"{'Metric':<16} | {'Original (best.pt)':<22} | {'Full-Data (best.pt)':<22} | {'Multi-Dataset (best.pt)':<22}")
    print("-" * 90)
    for m in ["accuracy", "dice", "sensitivity", "specificity", "precision", "auc"]:
        val_orig = f"{agg_orig_on_orig['mean_' + m]:.4f} ± {agg_orig_on_orig['std_' + m]:.4f}"
        val_full = f"{agg_full_on_orig['mean_' + m]:.4f} ± {agg_full_on_orig['std_' + m]:.4f}"
        val_multi = f"{agg_multi_on_orig['mean_' + m]:.4f} ± {agg_multi_on_orig['std_' + m]:.4f}" if agg_multi_on_orig else "N/A"
        print(f"{m.capitalize():<16} | {val_orig:<22} | {val_full:<22} | {val_multi:<22}")

    print("\n" + "=" * 90)
    print("TABLE B: Evaluation on FULL-DATA DRIVE Cache (multi-dataset SLIC parameters)")
    print(f"{'Metric':<16} | {'Original (best.pt)':<22} | {'Full-Data (best.pt)':<22} | {'Multi-Dataset (best.pt)':<22}")
    print("-" * 90)
    for m in ["accuracy", "dice", "sensitivity", "specificity", "precision", "auc"]:
        val_orig = f"{agg_orig_on_full['mean_' + m]:.4f} ± {agg_orig_on_full['std_' + m]:.4f}"
        val_full = f"{agg_full_on_full['mean_' + m]:.4f} ± {agg_full_on_full['std_' + m]:.4f}"
        val_multi = f"{agg_multi_on_full['mean_' + m]:.4f} ± {agg_multi_on_full['std_' + m]:.4f}" if agg_multi_on_full else "N/A"
        print(f"{m.capitalize():<16} | {val_orig:<22} | {val_full:<22} | {val_multi:<22}")

    # Per-sample Breakdown Table
    print("\n" + "=" * 90)
    print("PER-SAMPLE BREAKDOWN ON ORIGINAL DRIVE CACHE (Threshold = 0.50)")
    print(f"{'Sample':<15} | {'Model':<22} | {'Accuracy':<10} | {'Dice':<10} | {'Sens':<10} | {'Spec':<10} | {'Prec':<10} | {'AUC':<10}")
    print("-" * 90)
    for i in range(len(res_orig_on_orig_cache)):
        s = res_orig_on_orig_cache[i]["sample"]
        ro = res_orig_on_orig_cache[i]
        rf = res_full_on_orig_cache[i]
        print(f"{s:<15} | {'Original best.pt':<22} | {ro['accuracy']:<10.4f} | {ro['dice']:<10.4f} | {ro['sensitivity']:<10.4f} | {ro['specificity']:<10.4f} | {ro['precision']:<10.4f} | {ro['auc']:<10.4f}")
        print(f"{s:<15} | {'Full-Data best.pt':<22} | {rf['accuracy']:<10.4f} | {rf['dice']:<10.4f} | {rf['sensitivity']:<10.4f} | {rf['specificity']:<10.4f} | {rf['precision']:<10.4f} | {rf['auc']:<10.4f}")
        if res_multi_on_orig_cache:
            rm = res_multi_on_orig_cache[i]
            print(f"{s:<15} | {'Multi-Dataset best':<22} | {rm['accuracy']:<10.4f} | {rm['dice']:<10.4f} | {rm['sensitivity']:<10.4f} | {rm['specificity']:<10.4f} | {rm['precision']:<10.4f} | {rm['auc']:<10.4f}")
        print("-" * 90)

    # Save JSON summary
    comparison_data = {
        "evaluation_protocol": "Exact original DRIVE validation set (37_training, 38_training, 39_training, 40_training) at fixed threshold 0.50",
        "original_cache_results": {
            "original_checkpoint": {"aggregate": agg_orig_on_orig, "per_sample": res_orig_on_orig_cache},
            "fulldata_checkpoint": {"aggregate": agg_full_on_orig, "per_sample": res_full_on_orig_cache},
            "multidataset_checkpoint": {"aggregate": agg_multi_on_orig, "per_sample": res_multi_on_orig_cache} if agg_multi_on_orig else None
        },
        "fulldata_cache_results": {
            "original_checkpoint": {"aggregate": agg_orig_on_full, "per_sample": res_orig_on_full_cache},
            "fulldata_checkpoint": {"aggregate": agg_full_on_full, "per_sample": res_full_on_full_cache},
            "multidataset_checkpoint": {"aggregate": agg_multi_on_full, "per_sample": res_multi_on_full_cache} if agg_multi_on_full else None
        }
    }

    out_json = OUT_DIR / "drive_val_comparison.json"
    with open(out_json, "w") as f:
        json.dump(comparison_data, f, indent=2)
    print(f"\nSaved detailed comparison JSON to: {out_json}")

if __name__ == "__main__":
    main()
