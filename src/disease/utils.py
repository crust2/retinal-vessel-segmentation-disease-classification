"""Utility functions for disease classification: class weights, metrics, and evaluation."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
)

from . import CATEGORIES, CATEGORY_NAMES


def compute_class_weights(
    df: pd.DataFrame,
    categories: list[str] = CATEGORIES,
    min_weight: float = 1.0,
    max_weight: float = 5.0,
) -> torch.Tensor:
    """Compute moderated pos_weight for BCEWithLogitsLoss to handle class imbalance.

    Uses square-root class frequency balancing clamped to [min_weight, max_weight]
    to prevent minority classes from overpowering negative examples while mitigating
    imbalance.

    pos_weight[i] = clip(sqrt(num_negatives[i] / max(num_positives[i], 1)), min_weight, max_weight)

    Args:
        df: Annotation DataFrame.
        categories: Label column names.
        min_weight: Minimum clamp bound (default: 1.0).
        max_weight: Maximum clamp bound (default: 5.0).

    Returns:
        Tensor of shape [num_classes] with positive class weights.
    """
    n_total = len(df)
    weights = []
    for cat in categories:
        if cat not in df.columns:
            weights.append(min_weight)
            continue
        n_pos = float(df[cat].sum())
        n_neg = float(n_total - n_pos)
        if n_pos <= 0 or n_neg <= 0:
            weights.append(min_weight)
        else:
            ratio = n_neg / n_pos
            sqrt_weight = float(np.sqrt(ratio))
            clamped = float(np.clip(sqrt_weight, min_weight, max_weight))
            weights.append(clamped)
    return torch.tensor(weights, dtype=torch.float32)


def compute_metrics(
    labels: np.ndarray,
    predictions: np.ndarray,
    probabilities: np.ndarray,
    categories: list[str] = CATEGORIES,
    threshold: float = 0.5,
) -> dict:
    """Compute comprehensive evaluation metrics including specificity and confusion counts.

    Args:
        labels: Ground truth binary labels [N, C].
        predictions: Binary predictions [N, C] (after thresholding).
        probabilities: Raw probabilities [N, C] (before thresholding).
        categories: Category names.
        threshold: Decision threshold used.

    Returns:
        Dictionary with per-category and aggregate metrics.
    """
    results = {
        "threshold": threshold,
        "n_samples": int(labels.shape[0]),
        "per_category": {},
    }

    # Per-category metrics
    for i, cat in enumerate(categories):
        cat_labels = labels[:, i]
        cat_preds = predictions[:, i]
        cat_probs = probabilities[:, i]

        n_pos = int(cat_labels.sum())
        n_neg = int(len(cat_labels) - n_pos)

        tp = int(np.logical_and(cat_preds == 1, cat_labels == 1).sum())
        fp = int(np.logical_and(cat_preds == 1, cat_labels == 0).sum())
        tn = int(np.logical_and(cat_preds == 0, cat_labels == 0).sum())
        fn = int(np.logical_and(cat_preds == 0, cat_labels == 1).sum())

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        f1 = (
            2 * precision * recall / (precision + recall)
            if (precision + recall) > 0
            else 0.0
        )

        cat_result = {
            "name": CATEGORY_NAMES.get(cat, cat),
            "n_positive": n_pos,
            "n_negative": n_neg,
            "confusion_counts": {
                "tp": tp,
                "fp": fp,
                "tn": tn,
                "fn": fn,
            },
            "tp": tp,
            "fp": fp,
            "tn": tn,
            "fn": fn,
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "specificity": round(specificity, 4),
            "f1": round(f1, 4),
        }

        # ROC-AUC: only compute if both classes are present
        if n_pos > 0 and n_neg > 0:
            try:
                auc = float(roc_auc_score(cat_labels, cat_probs))
                cat_result["roc_auc"] = round(auc, 4)
            except ValueError:
                cat_result["roc_auc"] = None
                cat_result["roc_auc_note"] = "Could not compute (insufficient class variation)"
        else:
            cat_result["roc_auc"] = None
            cat_result["roc_auc_note"] = (
                f"Undefined: {'no positives' if n_pos == 0 else 'no negatives'} in set"
            )

        # AUPRC (Average Precision / PR-AUC)
        if n_pos > 0:
            try:
                auprc = float(average_precision_score(cat_labels, cat_probs))
                cat_result["auprc"] = round(auprc, 4)
            except ValueError:
                cat_result["auprc"] = None
        else:
            cat_result["auprc"] = None

        results["per_category"][cat] = cat_result

    # Aggregate metrics
    # Macro averages
    macro_prec, macro_rec, macro_f1, _ = precision_recall_fscore_support(
        labels, predictions, average="macro", zero_division=0
    )
    macro_spec = float(np.mean([results["per_category"][c]["specificity"] for c in categories]))

    # Micro averages
    micro_prec, micro_rec, micro_f1, _ = precision_recall_fscore_support(
        labels, predictions, average="micro", zero_division=0
    )
    tot_tn = sum(results["per_category"][c]["tn"] for c in categories)
    tot_fp = sum(results["per_category"][c]["fp"] for c in categories)
    micro_spec = float(tot_tn / (tot_tn + tot_fp)) if (tot_tn + tot_fp) > 0 else 0.0

    results["macro"] = {
        "precision": round(float(macro_prec), 4),
        "recall": round(float(macro_rec), 4),
        "specificity": round(macro_spec, 4),
        "f1": round(float(macro_f1), 4),
    }
    results["micro"] = {
        "precision": round(float(micro_prec), 4),
        "recall": round(float(micro_rec), 4),
        "specificity": round(micro_spec, 4),
        "f1": round(float(micro_f1), 4),
    }

    # Overall ROC-AUC and AUPRC (macro, only for valid categories)
    valid_aucs = []
    valid_auprcs = []
    for cat in categories:
        cat_result = results["per_category"][cat]
        if cat_result.get("roc_auc") is not None:
            valid_aucs.append(cat_result["roc_auc"])
        if cat_result.get("auprc") is not None:
            valid_auprcs.append(cat_result["auprc"])

    if valid_aucs:
        results["macro"]["roc_auc"] = round(float(np.mean(valid_aucs)), 4)
        results["macro"]["roc_auc_n_categories"] = len(valid_aucs)
    else:
        results["macro"]["roc_auc"] = None

    if valid_auprcs:
        results["macro"]["auprc"] = round(float(np.mean(valid_auprcs)), 4)
        results["macro"]["auprc_n_categories"] = len(valid_auprcs)
    else:
        results["macro"]["auprc"] = None

    return results


def find_optimal_thresholds(
    labels: np.ndarray,
    probabilities: np.ndarray,
    categories: list[str] = CATEGORIES,
    metric: str = "f1",
    default_threshold: float = 0.5,
    min_specificity: float = 0.50,
    min_precision: float = 0.05,
) -> dict[str, float]:
    """Find constrained per-category optimal decision thresholds on validation data.

    Prevents degenerate threshold collapse (e.g. lowering threshold to classify
    nearly all negative cases as positive just to artificially boost recall and F1).

    Constraints enforced:
    1. If class ROC-AUC <= 0.52 (uninformative/random predictions), the threshold
       retains default_threshold (0.50) without lower tuning.
    2. Candidate thresholds must maintain specificity >= min_specificity (default 0.50).
    3. Candidate thresholds must maintain precision >= min_precision (default 0.05).
    4. If no constrained threshold achieves a higher F1 than default_threshold,
       default_threshold is retained.

    Args:
        labels: Ground truth binary labels [N, C].
        probabilities: Model probabilities [N, C].
        categories: Category names.
        metric: Metric to optimize ('f1').
        default_threshold: Fallback threshold when uninformative (0.5).
        min_specificity: Minimum required specificity to accept a threshold (0.50).
        min_precision: Minimum required precision to accept a threshold (0.05).

    Returns:
        Dictionary mapping category name to optimal threshold.
    """
    thresholds = {}
    for i, cat in enumerate(categories):
        cat_labels = labels[:, i]
        cat_probs = probabilities[:, i]

        n_pos = cat_labels.sum()
        n_neg = len(cat_labels) - n_pos

        if n_pos == 0 or n_neg == 0:
            thresholds[cat] = default_threshold
            continue

        # Check ROC-AUC for this category
        try:
            auc = roc_auc_score(cat_labels, cat_probs)
        except ValueError:
            auc = 0.5

        # Calculate baseline metrics at default_threshold
        base_preds = (cat_probs >= default_threshold).astype(float)
        base_tp = int(np.logical_and(base_preds == 1, cat_labels == 1).sum())
        base_fp = int(np.logical_and(base_preds == 1, cat_labels == 0).sum())
        base_tn = int(np.logical_and(base_preds == 0, cat_labels == 0).sum())
        base_precision = base_tp / (base_tp + base_fp) if (base_tp + base_fp) > 0 else 0.0
        base_recall = base_tp / n_pos if n_pos > 0 else 0.0
        base_f1 = (
            2 * base_precision * base_recall / (base_precision + base_recall)
            if (base_precision + base_recall) > 0
            else 0.0
        )

        # If model has essentially no discrimination (AUC <= 0.52), retain default threshold
        if auc <= 0.52:
            thresholds[cat] = default_threshold
            continue

        best_t = default_threshold
        best_score = base_f1

        # Search grid from 0.20 to 0.85 in steps of 0.05
        for t in np.arange(0.20, 0.86, 0.05):
            t_round = float(round(t, 2))
            preds = (cat_probs >= t_round).astype(float)

            tp = int(np.logical_and(preds == 1, cat_labels == 1).sum())
            fp = int(np.logical_and(preds == 1, cat_labels == 0).sum())
            tn = int(np.logical_and(preds == 0, cat_labels == 0).sum())
            fn = int(np.logical_and(preds == 0, cat_labels == 1).sum())

            precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0

            # Disqualify candidate threshold if specificity or precision collapse
            if specificity < min_specificity:
                continue
            if precision < min_precision and tp > 0:
                continue

            score = (
                2 * precision * recall / (precision + recall)
                if (precision + recall) > 0
                else 0.0
            )

            # Require strict F1 improvement
            if score > best_score:
                best_score = score
                best_t = t_round

        thresholds[cat] = best_t

    return thresholds


def save_results(results: dict, output_dir: str, filename: str = "evaluation_results.json"):
    """Save evaluation results to JSON.

    Args:
        results: Results dictionary.
        output_dir: Output directory path.
        filename: Output filename.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / filename
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2)
    return str(output_path)
