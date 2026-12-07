"""Evaluation script for ODIR-5K disease classification.

Loads the best checkpoint and evaluates on the validation set.
Reports per-category and aggregate metrics, finds optimal thresholds.

Usage:
    python scripts/evaluate_disease.py --config configs/odir5k.yaml
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.disease.dataset import (
    ODIR5KDataset,
    load_annotations,
    patient_stratified_split,
)
from src.disease.model import PairedEyeClassifier
from src.disease.transforms import get_val_transforms
from src.disease.utils import (
    compute_metrics,
    find_optimal_thresholds,
    save_results,
)
from src.disease import CATEGORIES, CATEGORY_NAMES


def main():
    parser = argparse.ArgumentParser(description="Evaluate ODIR-5K disease classifier")
    parser.add_argument(
        "--config", type=str, default="configs/odir5k.yaml",
        help="Path to configuration YAML"
    )
    parser.add_argument(
        "--checkpoint", type=str, default=None,
        help="Path to checkpoint (default: checkpoint_dir/best.pt)"
    )
    parser.add_argument(
        "--split", type=str, default="val", choices=["val", "train"],
        help="Which split to evaluate on"
    )
    args = parser.parse_args()

    # Load config
    with open(args.config, "r") as f:
        config = yaml.safe_load(f)

    device = torch.device(
        config["runtime"]["device"] if torch.cuda.is_available() else "cpu"
    )

    # Load annotations and split
    df = load_annotations(config["dataset"]["excel_path"])
    train_df, val_df = patient_stratified_split(
        df,
        val_ratio=config["dataset"]["val_ratio"],
        seed=config["runtime"]["seed"],
    )

    eval_df = val_df if args.split == "val" else train_df
    print(f"Evaluating on {args.split} set: {len(eval_df)} patients")

    # Create dataset
    transform = get_val_transforms(config["training"]["image_size"])
    dataset = ODIR5KDataset(
        eval_df, config["dataset"]["train_image_dir"], transform=transform
    )
    loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=config["training"]["batch_size"],
        shuffle=False,
        num_workers=config["training"].get("num_workers", 2),
    )

    # Load model
    checkpoint_path = args.checkpoint or str(
        Path(config["training"]["checkpoint_dir"]) / "best.pt"
    )
    print(f"Loading checkpoint: {checkpoint_path}")

    model = PairedEyeClassifier(
        encoder_name=config["model"]["encoder"],
        pretrained=False,  # weights come from checkpoint
        encoder_dim=config["model"]["encoder_dim"],
        fusion_dim=config["model"]["fusion_dim"],
        num_classes=config["model"]["num_classes"],
        dropout=config["model"]["dropout"],
    ).to(device)

    ckpt = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    print(f"Loaded checkpoint from epoch {ckpt.get('epoch', '?')}")

    # Run inference
    print("\nRunning inference...")
    start_time = time.time()
    all_labels = []
    all_probs = []

    with torch.no_grad():
        for batch in loader:
            left = batch["left_image"].to(device)
            right = batch["right_image"].to(device)
            labels = batch["labels"]

            probs = model.predict_proba(left, right)
            all_labels.append(labels.numpy())
            all_probs.append(probs.cpu().numpy())

    inference_time = time.time() - start_time
    all_labels = np.concatenate(all_labels, axis=0)
    all_probs = np.concatenate(all_probs, axis=0)

    print(f"Inference time: {inference_time:.2f}s ({inference_time/len(dataset)*1000:.1f}ms/sample)")

    # Evaluate with default threshold
    default_threshold = config["evaluation"]["default_threshold"]
    all_preds_default = (all_probs >= default_threshold).astype(float)
    metrics_default = compute_metrics(
        all_labels, all_preds_default, all_probs, CATEGORIES, default_threshold
    )
    metrics_default["inference_time_seconds"] = inference_time
    metrics_default["inference_ms_per_sample"] = inference_time / len(dataset) * 1000

    # Find optimal thresholds on validation data
    optimal_thresholds = find_optimal_thresholds(all_labels, all_probs, CATEGORIES)
    print(f"\nOptimal thresholds (from validation): {optimal_thresholds}")

    # Evaluate with optimal thresholds
    all_preds_optimal = np.zeros_like(all_probs)
    for i, cat in enumerate(CATEGORIES):
        all_preds_optimal[:, i] = (all_probs[:, i] >= optimal_thresholds[cat]).astype(float)
    metrics_optimal = compute_metrics(
        all_labels, all_preds_optimal, all_probs, CATEGORIES, threshold="per-category-optimal"
    )

    # Print results
    print(f"\n{'='*92}")
    print(f"EVALUATION RESULTS ({args.split} set, {len(dataset)} patients)")
    print(f"{'='*92}")

    print(f"\n--- Primary Evaluation: Default Threshold ({default_threshold}) ---")
    print(f"{'Cat':<4} {'Name':<36} {'TP':>4} {'FP':>4} {'FN':>4} {'TN':>4} {'Prec':>6} {'Rec':>6} {'Spec':>6} {'F1':>6} {'AUC':>6}")
    print("-" * 92)
    for cat in CATEGORIES:
        m = metrics_default["per_category"][cat]
        auc_str = f"{m['roc_auc']:.4f}" if m["roc_auc"] is not None else "N/A"
        print(
            f"{cat:<4} {m['name'][:35]:<36} {m['tp']:>4d} {m['fp']:>4d} {m['fn']:>4d} {m['tn']:>4d} "
            f"{m['precision']:>6.4f} {m['recall']:>6.4f} {m['specificity']:>6.4f} {m['f1']:>6.4f} {auc_str:>6}"
        )
    print("-" * 92)
    print(
        f"{'Macro Average':<54} {'':>16} "
        f"{metrics_default['macro']['precision']:>6.4f} {metrics_default['macro']['recall']:>6.4f} "
        f"{metrics_default['macro']['specificity']:>6.4f} {metrics_default['macro']['f1']:>6.4f}"
    )
    print(
        f"{'Micro Average':<54} {'':>16} "
        f"{metrics_default['micro']['precision']:>6.4f} {metrics_default['micro']['recall']:>6.4f} "
        f"{metrics_default['micro']['specificity']:>6.4f} {metrics_default['micro']['f1']:>6.4f}"
    )
    if metrics_default["macro"].get("roc_auc"):
        print(f"Macro ROC-AUC: {metrics_default['macro']['roc_auc']:.4f} (across {metrics_default['macro']['roc_auc_n_categories']} categories)")

    print(f"\n--- Secondary Analysis: Constrained Tuned Thresholds (Calibration Analysis) ---")
    print(f"NOTE: Thresholds tuned on validation data represent optimistic in-sample calibration.")
    print(f"{'Cat':<4} {'Thresh':>6} {'TP':>4} {'FP':>4} {'FN':>4} {'TN':>4} {'Prec':>6} {'Rec':>6} {'Spec':>6} {'F1':>6}")
    print("-" * 68)
    for cat in CATEGORIES:
        m = metrics_optimal["per_category"][cat]
        t = optimal_thresholds[cat]
        print(
            f"{cat:<4} {t:>6.2f} {m['tp']:>4d} {m['fp']:>4d} {m['fn']:>4d} {m['tn']:>4d} "
            f"{m['precision']:>6.4f} {m['recall']:>6.4f} {m['specificity']:>6.4f} {m['f1']:>6.4f}"
        )
    print("-" * 68)
    print(
        f"{'Macro Average':<12} {'':>16} "
        f"{metrics_optimal['macro']['precision']:>6.4f} {metrics_optimal['macro']['recall']:>6.4f} "
        f"{metrics_optimal['macro']['specificity']:>6.4f} {metrics_optimal['macro']['f1']:>6.4f}"
    )

    # Save results
    output_dir = config["evaluation"]["output_dir"]
    results = {
        "split": args.split,
        "n_patients": len(dataset),
        "checkpoint": checkpoint_path,
        "calibration_note": (
            "Thresholds were tuned on the validation set using clinical constraints "
            "(min_specificity=0.50, min_precision=0.05, no tuning for AUC <= 0.52). "
            "Metrics evaluated on the same split are optimistic and provided for calibration analysis."
        ),
        "default_threshold_metrics": metrics_default,
        "optimal_thresholds": optimal_thresholds,
        "optimal_threshold_metrics": metrics_optimal,
    }
    output_path = save_results(results, output_dir, f"evaluation_{args.split}.json")
    print(f"\nResults saved to: {output_path}")


if __name__ == "__main__":
    main()
