"""
Comprehensive Controlled Evaluation: Baseline vs Pixel-Level Guided Refinement.

Scientifically Rigorous Protocol:
1. Tune guided refinement parameters (r, eps, blend_weight, threshold) STRICTLY on the 134 validation graphs.
2. Select optimal configuration (r*, eps*, blend*, tau*) maximizing Macro Validation Dice.
3. Freeze all hyperparameters and evaluate on the untouched 237-image held-out test cohort.
4. Report side-by-side comparison across all 7 metrics:
   - Dice
   - IoU
   - Sensitivity
   - Specificity
   - Precision
   - Accuracy
   - ROC-AUC
5. Compute per-dataset breakdowns and non-parametric 95% bootstrap confidence intervals.
"""
import sys
import json
import csv
import argparse
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(r"D:\aiml\retinal_vessel_segmentation")
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.hybrid_model import HybridVesselSegmentationModel
from src.reconstruction import reconstruct_mask, binarize
from src.refinement import refine_probability_map
from src.metrics import pixel_metrics

CACHE_DIR = PROJECT_ROOT / "data" / "cache" / "multidataset"
OUT_DIR = PROJECT_ROOT / "outputs" / "segmentation_multidataset" / "eval_refinement"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def load_model(ckpt_path: Path, device: torch.device):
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


def predict_split(model, split: str, device: torch.device):
    split_dir = CACHE_DIR / split
    cache_files = sorted(list(split_dir.glob("*.pt")))
    print(f"Loading and predicting on {len(cache_files)} {split} samples...", flush=True)
    results = []
    with torch.no_grad():
        for f in cache_files:
            data = torch.load(f, weights_only=False)
            x = data["x"].to(device)
            edge_index = data["edge_index"].to(device)
            pos = data["pos"].to(device)
            probs = model.predict_proba(x, edge_index, pos).cpu().numpy()
            prob_map = reconstruct_mask(probs, data["label_map"])
            results.append({
                "dataset": data["dataset"],
                "sample": f.stem,
                "prob_map": prob_map,
                "gt_mask": data.get("gt_mask"),
                "fov_mask": data["fov_mask"],
                "orig_img": data.get("original_image"),
                "has_gt": data.get("has_gt", False) and data.get("gt_mask") is not None,
            })
    return results


def bootstrap_ci(values, n_boot=1000, ci=95, seed=42):
    rng = np.random.default_rng(seed)
    arr = np.array(values)
    boot_means = [rng.choice(arr, size=len(arr), replace=True).mean() for _ in range(n_boot)]
    alpha = (100 - ci) / 2.0
    low = np.percentile(boot_means, alpha)
    high = np.percentile(boot_means, 100 - alpha)
    return round(float(low), 4), round(float(high), 4)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, default="checkpoints/segmentation_multidataset/best.pt")
    args = parser.parse_args()

    ckpt_path = PROJECT_ROOT / args.checkpoint
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("=" * 85, flush=True)
    print("CONTROLLED EXPERIMENT: BASELINE GNN vs PIXEL-LEVEL GUIDED REFINEMENT", flush=True)
    print(f"Checkpoint: {ckpt_path}", flush=True)
    print(f"Device: {device}", flush=True)
    print("=" * 85, flush=True)

    model = load_model(ckpt_path, device)

    # -------------------------------------------------------------
    # Step 1: Tune Refinement Strictly on Validation Split (134 graphs)
    # -------------------------------------------------------------
    print("\n--- STEP 1: VALIDATION HYPERPARAMETER OPTIMIZATION (134 samples) ---", flush=True)
    val_preds = predict_split(model, "val", device)

    r_candidates = [2, 4, 6]
    eps_candidates = [1e-3, 1e-2]
    blend_candidates = [0.85, 1.0]
    th_candidates = [0.50, 0.55, 0.60, 0.65, 0.70]

    best_val_dice = -1.0
    best_config = None

    for r in r_candidates:
        for eps in eps_candidates:
            for blend in blend_candidates:
                # Precompute refined probability maps for this (r, eps, blend)
                refined_val = []
                for p in val_preds:
                    if not p["has_gt"]:
                        continue
                    q = refine_probability_map(
                        p["prob_map"], p["orig_img"], p["fov_mask"],
                        r=r, eps=eps, blend_weight=blend
                    )
                    refined_val.append({"q": q, "gt": p["gt_mask"], "fov": p["fov_mask"]})

                for th in th_candidates:
                    dices = []
                    for rv in refined_val:
                        bin_m = binarize(rv["q"], th)
                        m = pixel_metrics(bin_m, rv["gt"], rv["fov"], None)
                        dices.append(m["dice"])
                    mean_dice = float(np.mean(dices))
                    if mean_dice > best_val_dice:
                        best_val_dice = mean_dice
                        best_config = {"r": r, "eps": eps, "blend_weight": blend, "threshold": th}

    print("\n" + "*" * 85, flush=True)
    print("OPTIMAL VALIDATION REFINEMENT CONFIGURATION FOUND (Selected strictly on val):", flush=True)
    print(f"  Radius (r*):          {best_config['r']}", flush=True)
    print(f"  Regularization (eps*):{best_config['eps']}", flush=True)
    print(f"  Blend Weight (w*):    {best_config['blend_weight']}", flush=True)
    print(f"  Threshold (tau*):     {best_config['threshold']}", flush=True)
    print(f"  Best Validation Dice: {best_val_dice:.4f} (vs Baseline Val Dice 0.6253)", flush=True)
    print("*" * 85, flush=True)

    # -------------------------------------------------------------
    # Step 2: Frozen Held-Out Test Evaluation (237 annotated images)
    # -------------------------------------------------------------
    print("\n--- STEP 2: EVALUATION ON HELD-OUT TEST COHORT (237 samples) ---", flush=True)
    test_preds = predict_split(model, "test", device)

    baseline_metrics = []
    refined_metrics = []
    per_image_records = []

    for idx, p in enumerate(test_preds):
        if not p["has_gt"]:
            continue
        ds = p["dataset"]
        stem = p["sample"]
        gt = p["gt_mask"]
        fov = p["fov_mask"]
        orig = p["orig_img"]

        # Baseline: raw GNN at validation-optimal tau* = 0.70
        base_prob = p["prob_map"]
        base_bin = binarize(base_prob, 0.70)
        m_base = pixel_metrics(base_bin, gt, fov, base_prob)
        m_base["dataset"] = ds
        m_base["sample"] = stem
        baseline_metrics.append(m_base)

        # Refined: guided refinement at frozen validation-optimal (r*, eps*, blend*, tau*)
        q_ref = refine_probability_map(
            base_prob, orig, fov,
            r=best_config["r"],
            eps=best_config["eps"],
            blend_weight=best_config["blend_weight"]
        )
        ref_bin = binarize(q_ref, best_config["threshold"])
        m_ref = pixel_metrics(ref_bin, gt, fov, q_ref)
        m_ref["dataset"] = ds
        m_ref["sample"] = stem
        refined_metrics.append(m_ref)

        per_image_records.append({
            "dataset": ds,
            "sample": stem,
            "baseline_dice": round(m_base["dice"], 4),
            "refined_dice": round(m_ref["dice"], 4),
            "dice_delta": round(m_ref["dice"] - m_base["dice"], 4),
            "baseline_sensitivity": round(m_base["sensitivity"], 4),
            "refined_sensitivity": round(m_ref["sensitivity"], 4),
            "baseline_specificity": round(m_base["specificity"], 4),
            "refined_specificity": round(m_ref["specificity"], 4),
            "baseline_auc": round(m_base["auc"], 4) if m_base.get("auc") is not None else None,
            "refined_auc": round(m_ref["auc"], 4) if m_ref.get("auc") is not None else None,
        })

    # Summary aggregations
    metric_keys = ["dice", "iou", "sensitivity", "specificity", "precision", "accuracy", "auc"]

    def aggregate_list(m_list):
        agg = {}
        for k in metric_keys:
            vals = [m[k] for m in m_list if m.get(k) is not None]
            if vals:
                mean_val = float(np.mean(vals))
                ci_low, ci_high = bootstrap_ci(vals)
                agg[k] = {
                    "mean": round(mean_val, 4),
                    "ci_95": [ci_low, ci_high]
                }
            else:
                agg[k] = None
        return agg

    summary = {
        "refinement_config": best_config,
        "best_validation_dice": round(best_val_dice, 4),
        "overall_comparison": {
            "count": len(baseline_metrics),
            "baseline": aggregate_list(baseline_metrics),
            "refined": aggregate_list(refined_metrics),
        },
        "by_dataset": {}
    }

    datasets = sorted(list({m["dataset"] for m in baseline_metrics}))
    for ds in datasets:
        ds_base = [m for m in baseline_metrics if m["dataset"] == ds]
        ds_ref = [m for m in refined_metrics if m["dataset"] == ds]
        summary["by_dataset"][ds] = {
            "count": len(ds_base),
            "baseline": aggregate_list(ds_base),
            "refined": aggregate_list(ds_ref),
        }

    # Print summary table
    print("\n" + "=" * 95, flush=True)
    print(f"{'Dataset':<10} | {'Count':<6} | {'Baseline Dice':<16} | {'Refined Dice':<16} | {'Dice Delta':<12} | {'Sens Delta':<12}", flush=True)
    print("-" * 95, flush=True)

    for ds in datasets:
        ds_sum = summary["by_dataset"][ds]
        b_d = ds_sum["baseline"]["dice"]["mean"]
        r_d = ds_sum["refined"]["dice"]["mean"]
        b_s = ds_sum["baseline"]["sensitivity"]["mean"]
        r_s = ds_sum["refined"]["sensitivity"]["mean"]
        delta_d = r_d - b_d
        delta_s = r_s - b_s
        print(f"{ds:<10} | {ds_sum['count']:<6} | {b_d:<16.4f} | {r_d:<16.4f} | {delta_d:+12.4f} | {delta_s:+12.4f}", flush=True)

    print("-" * 95, flush=True)
    ov = summary["overall_comparison"]
    b_ov_d = ov["baseline"]["dice"]["mean"]
    r_ov_d = ov["refined"]["dice"]["mean"]
    b_ov_s = ov["baseline"]["sensitivity"]["mean"]
    r_ov_s = ov["refined"]["sensitivity"]["mean"]
    delta_ov_d = r_ov_d - b_ov_d
    delta_ov_s = r_ov_s - b_ov_s
    print(f"{'OVERALL':<10} | {ov['count']:<6} | {b_ov_d:<16.4f} | {r_ov_d:<16.4f} | {delta_ov_d:+12.4f} | {delta_ov_s:+12.4f}", flush=True)
    print("=" * 95, flush=True)

    # Save deliverables
    json_path = OUT_DIR / "refinement_comparison.json"
    with open(json_path, "w") as f:
        json.dump(summary, f, indent=2)

    csv_path = OUT_DIR / "refinement_comparison.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Cohort", "Count", "Metric", "Baseline_Mean", "Baseline_CI95_Low", "Baseline_CI95_High", "Refined_Mean", "Refined_CI95_Low", "Refined_CI95_High", "Absolute_Delta"])
        for cohort, data in [("OVERALL", ov)] + [(ds, summary["by_dataset"][ds]) for ds in datasets]:
            cnt = data["count"]
            for k in metric_keys:
                if data["baseline"][k] is not None and data["refined"][k] is not None:
                    bm = data["baseline"][k]["mean"]
                    bci = data["baseline"][k]["ci_95"]
                    rm = data["refined"][k]["mean"]
                    rci = data["refined"][k]["ci_95"]
                    delta = round(rm - bm, 4)
                    writer.writerow([cohort, cnt, k, bm, bci[0], bci[1], rm, rci[0], rci[1], delta])

    per_img_csv = OUT_DIR / "per_image_refined.csv"
    with open(per_img_csv, "w", newline="") as f:
        fieldnames = list(per_image_records[0].keys())
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(per_image_records)

    print(f"\nSaved deliverables to:\n  {json_path}\n  {csv_path}\n  {per_img_csv}", flush=True)


if __name__ == "__main__":
    main()
