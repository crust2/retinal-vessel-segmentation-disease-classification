"""
Threshold Optimization on Validation Split & Evaluation on Held-Out Test Set.

Scientifically rigorous protocol:
1. Predict probabilities on internal validation set (134 graphs: DRIVE, CHASE, HRF, FIVES).
2. Sweep thresholds from 0.30 to 0.70 with step 0.05 on VALIDATION DATA ONLY.
3. Select optimal threshold tau* maximizing Macro Validation Dice.
4. Apply both fixed default (tau = 0.50) and validation-optimal (tau*) to the held-out test set
   (257 graphs: DRIVE, CHASE, HRF, FIVES, STARE; 237 with ground truth).
5. Compare metrics side-by-side without test-set leakage.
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


def predict_split(model, split: str, device: torch.device):
    split_dir = CACHE_DIR / split
    cache_files = sorted(list(split_dir.glob("*.pt")))
    print(f"Loading and predicting on {len(cache_files)} {split} samples...")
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
                "has_gt": data.get("has_gt", False) and data.get("gt_mask") is not None,
            })
    return results


def evaluate_at_threshold(predictions, threshold: float, compute_auc: bool = False):
    by_dataset = {}
    all_metrics = []

    for pred in predictions:
        if not pred["has_gt"]:
            continue
        prob_map = pred["prob_map"]
        gt_mask = pred["gt_mask"]
        fov_mask = pred["fov_mask"]
        ds = pred["dataset"]

        pred_bin = binarize(prob_map, threshold)
        m = pixel_metrics(pred_bin, gt_mask, fov_mask, prob_map if compute_auc else None)
        all_metrics.append(m)
        by_dataset.setdefault(ds, []).append(m)

    summary = {
        "threshold": threshold,
        "macro_dice": round(float(np.mean([m["dice"] for m in all_metrics])), 4),
        "macro_iou": round(float(np.mean([m.get("iou", m["dice"] / (2 - m["dice"] + 1e-8)) for m in all_metrics])), 4),
        "macro_sensitivity": round(float(np.mean([m["sensitivity"] for m in all_metrics])), 4),
        "macro_specificity": round(float(np.mean([m["specificity"] for m in all_metrics])), 4),
        "macro_precision": round(float(np.mean([m.get("precision", 0.0) for m in all_metrics])), 4),
        "macro_accuracy": round(float(np.mean([m["accuracy"] for m in all_metrics])), 4),
        "macro_auc": round(float(np.mean([m["auc"] for m in all_metrics if m.get("auc") is not None])), 4) if compute_auc else None,
        "count": len(all_metrics),
        "by_dataset": {},
    }

    for ds, m_list in sorted(by_dataset.items()):
        summary["by_dataset"][ds] = {
            "count": len(m_list),
            "dice": round(float(np.mean([m["dice"] for m in m_list])), 4),
            "iou": round(float(np.mean([m.get("iou", m["dice"] / (2 - m["dice"] + 1e-8)) for m in m_list])), 4),
            "sensitivity": round(float(np.mean([m["sensitivity"] for m in m_list])), 4),
            "specificity": round(float(np.mean([m["specificity"] for m in m_list])), 4),
            "precision": round(float(np.mean([m.get("precision", 0.0) for m in m_list])), 4),
            "accuracy": round(float(np.mean([m["accuracy"] for m in m_list])), 4),
            "auc": round(float(np.mean([m["auc"] for m in m_list if m.get("auc") is not None])), 4) if compute_auc else None,
        }
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, default="checkpoints/segmentation_multidataset/best.pt")
    args = parser.parse_args()

    ckpt_path = PROJECT_ROOT / args.checkpoint
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Loading checkpoint from: {ckpt_path}", flush=True)
    print(f"Device: {device}", flush=True)
    model = load_model(ckpt_path, device)

    # Step 1: Validation Threshold Sweep
    print("\n" + "=" * 80, flush=True)
    print("STEP 1: VALIDATION SET THRESHOLD OPTIMIZATION (134 samples)", flush=True)
    print("=" * 80, flush=True)
    val_preds = predict_split(model, "val", device)

    thresholds = [0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70]
    val_sweep = []
    print(f"\n{'Thresh':<8} | {'ValDice':<10} | {'ValIoU':<10} | {'ValSens':<10} | {'ValSpec':<10} | {'ValPrec':<10} | {'ValAcc':<10}", flush=True)
    print("-" * 75, flush=True)
    best_th = 0.50
    best_val_dice = -1.0

    for th in thresholds:
        res = evaluate_at_threshold(val_preds, th, compute_auc=False)
        val_sweep.append(res)
        d = res["macro_dice"]
        print(f"{th:<8.2f} | {d:<10.4f} | {res['macro_iou']:<10.4f} | {res['macro_sensitivity']:<10.4f} | {res['macro_specificity']:<10.4f} | {res['macro_precision']:<10.4f} | {res['macro_accuracy']:<10.4f}", flush=True)
        if d > best_val_dice:
            best_val_dice = d
            best_th = th

    print("\n" + "*" * 75, flush=True)
    print(f"Optimal Validation Threshold Selected: tau* = {best_th:.2f} (Val Dice = {best_val_dice:.4f})", flush=True)
    print("*" * 75, flush=True)

    # Step 2: Test Set Evaluation at tau = 0.50 vs tau*
    print("\n" + "=" * 80, flush=True)
    print("STEP 2: HELD-OUT TEST EVALUATION (Fixed 0.50 vs Validation-Selected tau*)", flush=True)
    print("=" * 80, flush=True)
    test_preds = predict_split(model, "test", device)

    test_res_fixed = evaluate_at_threshold(test_preds, 0.50, compute_auc=True)
    test_res_optimal = evaluate_at_threshold(test_preds, best_th, compute_auc=True)

    print("\nCOMPARISON TABLE ON HELD-OUT TEST COHORT (237 Ground Truth Samples):")
    print(f"{'Cohort':<12} | {'Count':<6} | {'Dice (0.50)':<12} | {'Dice (' + str(best_th) + ')*':<12} | {'IoU (0.50)':<10} | {'IoU (' + str(best_th) + ')*':<10} | {'Sens (0.50)':<12} | {'Sens (' + str(best_th) + ')*':<12}")
    print("-" * 95)

    for ds in sorted(test_res_fixed["by_dataset"].keys()):
        f_m = test_res_fixed["by_dataset"][ds]
        o_m = test_res_optimal["by_dataset"][ds]
        print(f"{ds:<12} | {f_m['count']:<6} | {f_m['dice']:<12.4f} | {o_m['dice']:<12.4f} | {f_m['iou']:<10.4f} | {o_m['iou']:<10.4f} | {f_m['sensitivity']:<12.4f} | {o_m['sensitivity']:<12.4f}")

    print("-" * 95)
    print(f"{'OVERALL':<12} | {test_res_fixed['count']:<6} | {test_res_fixed['macro_dice']:<12.4f} | {test_res_optimal['macro_dice']:<12.4f} | {test_res_fixed['macro_iou']:<10.4f} | {test_res_optimal['macro_iou']:<10.4f} | {test_res_fixed['macro_sensitivity']:<12.4f} | {test_res_optimal['macro_sensitivity']:<12.4f}")
    print("=" * 95)

    # Step 3: Save JSON and CSV deliverables
    OUT_BASE.mkdir(parents=True, exist_ok=True)
    out_json = OUT_BASE / "threshold_optimization.json"
    deliverable = {
        "checkpoint": str(ckpt_path),
        "optimal_validation_threshold": best_th,
        "best_validation_dice": best_val_dice,
        "validation_sweep": val_sweep,
        "test_results_fixed_0_50": test_res_fixed,
        "test_results_optimal_tau": test_res_optimal,
    }
    with open(out_json, "w") as f:
        json.dump(deliverable, f, indent=2)
    print(f"\nSaved threshold optimization report to: {out_json}")

    # CSV summary
    out_csv = OUT_BASE / "threshold_optimization.csv"
    with open(out_csv, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Split", "Threshold", "Dataset", "Count", "Dice", "IoU", "Sensitivity", "Specificity", "Precision", "Accuracy", "ROC_AUC"])
        # Validation sweep summary
        for vs in val_sweep:
            writer.writerow(["val", vs["threshold"], "OVERALL", vs["count"], vs["macro_dice"], vs["macro_iou"], vs["macro_sensitivity"], vs["macro_specificity"], vs["macro_precision"], vs["macro_accuracy"], vs["macro_auc"]])
        # Test 0.50
        for ds, m in test_res_fixed["by_dataset"].items():
            writer.writerow(["test", 0.50, ds, m["count"], m["dice"], m["iou"], m["sensitivity"], m["specificity"], m["precision"], m["accuracy"], m["auc"]])
        writer.writerow(["test", 0.50, "OVERALL", test_res_fixed["count"], test_res_fixed["macro_dice"], test_res_fixed["macro_iou"], test_res_fixed["macro_sensitivity"], test_res_fixed["macro_specificity"], test_res_fixed["macro_precision"], test_res_fixed["macro_accuracy"], test_res_fixed["macro_auc"]])
        # Test optimal
        for ds, m in test_res_optimal["by_dataset"].items():
            writer.writerow(["test", best_th, ds, m["count"], m["dice"], m["iou"], m["sensitivity"], m["specificity"], m["precision"], m["accuracy"], m["auc"]])
        writer.writerow(["test", best_th, "OVERALL", test_res_optimal["count"], test_res_optimal["macro_dice"], test_res_optimal["macro_iou"], test_res_optimal["macro_sensitivity"], test_res_optimal["macro_specificity"], test_res_optimal["macro_precision"], test_res_optimal["macro_accuracy"], test_res_optimal["macro_auc"]])
    print(f"Saved CSV comparison table to: {out_csv}")


if __name__ == "__main__":
    main()
