"""Tests for disease classification utility functions: metrics, class weights, and threshold tuning."""

import numpy as np
import pandas as pd
import pytest
import torch

from src.disease import CATEGORIES
from src.disease.utils import (
    compute_class_weights,
    compute_metrics,
    find_optimal_thresholds,
)


class TestClassWeights:
    """Test moderated class weighting calculations."""

    def test_class_weights_clamping(self):
        """Weights should be square-root scaled and strictly clamped to [1.0, 5.0]."""
        # Create dataset with varying class frequencies
        n_samples = 1000
        data = {
            "N": [1] * 500 + [0] * 500,  # 50% positive -> ratio 1.0 -> sqrt 1.0 -> 1.0
            "D": [1] * 100 + [0] * 900,  # 10% positive -> ratio 9.0 -> sqrt 3.0 -> 3.0
            "G": [1] * 10 + [0] * 990,   # 1% positive  -> ratio 99.0 -> sqrt ~9.95 -> clamped to 5.0
            "C": [1] * 2 + [0] * 998,    # 0.2% positive -> ratio 499 -> clamped to 5.0
            "A": [1] * 50 + [0] * 950,   # 5% positive  -> ratio 19.0 -> sqrt ~4.36
            "H": [1] * 4 + [0] * 996,    # 0.4% positive -> clamped to 5.0
            "M": [1] * 200 + [0] * 800,  # 20% positive -> ratio 4.0 -> sqrt 2.0 -> 2.0
            "O": [1] * 300 + [0] * 700,  # 30% positive -> ratio ~2.33 -> sqrt ~1.53
        }
        df = pd.DataFrame(data)
        weights = compute_class_weights(df, CATEGORIES)

        assert isinstance(weights, torch.Tensor)
        assert len(weights) == 8
        assert (weights >= 1.0).all()
        assert (weights <= 5.0).all()

        # Specific assertions
        assert np.isclose(weights[0].item(), 1.0, atol=1e-3)   # N
        assert np.isclose(weights[1].item(), 3.0, atol=1e-3)   # D
        assert np.isclose(weights[2].item(), 5.0, atol=1e-3)   # G clamped
        assert np.isclose(weights[3].item(), 5.0, atol=1e-3)   # C clamped
        assert np.isclose(weights[6].item(), 2.0, atol=1e-3)   # M

    def test_class_weights_zero_safe(self):
        """Edge cases with 0 positives or 0 negatives should safely default to 1.0."""
        df = pd.DataFrame({
            "N": [0] * 100,  # 0 positives
            "D": [1] * 100,  # 0 negatives
            "G": [1] * 10 + [0] * 90,
            "C": [0] * 100,
            "A": [0] * 100,
            "H": [0] * 100,
            "M": [0] * 100,
            "O": [0] * 100,
        })
        weights = compute_class_weights(df, CATEGORIES)
        assert weights[0].item() == 1.0  # zero positive
        assert weights[1].item() == 1.0  # zero negative
        assert weights[2].item() == 3.0  # 90 / 10 = 9 -> sqrt = 3.0


class TestComputeMetrics:
    """Test comprehensive metric computation with specificity and confusion counts."""

    def test_specificity_and_confusion_counts(self):
        """Metrics should compute specificity and return confusion counts."""
        # Class 0: TP=2, FP=1, FN=1, TN=6
        # Sensitivity / Recall = 2 / (2 + 1) = 2/3 = 0.6667
        # Specificity = 6 / (6 + 1) = 6/7 = 0.8571
        labels = np.zeros((10, 8))
        labels[0:3, 0] = 1.0  # 3 positives

        preds = np.zeros((10, 8))
        preds[0:2, 0] = 1.0  # 2 TP
        preds[3, 0] = 1.0    # 1 FP

        probs = np.full((10, 8), 0.3)
        probs[0:2, 0] = 0.8
        probs[3, 0] = 0.6

        metrics = compute_metrics(labels, preds, probs, CATEGORIES, threshold=0.5)

        cat_n = metrics["per_category"]["N"]
        assert cat_n["tp"] == 2
        assert cat_n["fp"] == 1
        assert cat_n["fn"] == 1
        assert cat_n["tn"] == 6
        assert cat_n["confusion_counts"] == {"tp": 2, "fp": 1, "tn": 6, "fn": 1}
        assert np.isclose(cat_n["recall"], 2 / 3, atol=1e-3)
        assert np.isclose(cat_n["specificity"], 6 / 7, atol=1e-3)

        assert "specificity" in metrics["macro"]
        assert "specificity" in metrics["micro"]


class TestThresholdOptimization:
    """Test constrained threshold optimization against degenerate collapse."""

    def test_uninformative_scores_retain_default_threshold(self):
        """When scores have near-zero discrimination (AUC <= 0.52), threshold should remain 0.5."""
        np.random.seed(42)
        n_samples = 500
        # Imbalanced class: 25 positives (5%), 475 negatives
        labels = np.zeros((n_samples, 8))
        labels[:25, 4] = 1.0  # AMD (index 4)

        # Random uninformative probabilities around 0.45 - 0.48
        probs = np.random.uniform(0.40, 0.55, size=(n_samples, 8))

        thresholds = find_optimal_thresholds(
            labels, probs, CATEGORIES, default_threshold=0.5, min_specificity=0.50
        )

        # AMD should NOT be lowered to a degenerate threshold like 0.40
        assert thresholds["A"] == 0.5

    def test_degenerate_collapse_prevented_by_specificity_constraint(self):
        """Threshold search should reject thresholds that destroy specificity."""
        n_samples = 1000
        labels = np.zeros((n_samples, 8))
        labels[:50, 0] = 1.0  # 50 positives

        # Synthetic scores where 850 negatives also score 0.30
        # If threshold drops to 0.30, specificity = 100 / 950 = 10.5%
        probs = np.zeros((n_samples, 8))
        probs[:50, 0] = 0.30     # 50 Positives at 0.30
        probs[50:900, 0] = 0.30  # 850 Negatives also at 0.30
        probs[900:1000, 0] = 0.10 # 100 Negatives at 0.10

        thresholds = find_optimal_thresholds(
            labels, probs, CATEGORIES, default_threshold=0.5, min_specificity=0.50
        )

        # Threshold must not drop to 0.30 because specificity is only 10.5% (< 50%)
        assert thresholds["N"] >= 0.5
