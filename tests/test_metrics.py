import pytest
import numpy as np
from src.metrics import pixel_metrics

def test_pixel_metrics():
    pred_mask = np.array([
        [1, 1, 0],
        [1, 0, 0],
        [0, 0, 0]
    ], dtype=np.uint8)
    
    gt_mask = np.array([
        [1, 1, 0],
        [0, 0, 0],
        [0, 0, 1]
    ], dtype=bool)
    
    fov_mask = np.array([
        [1, 1, 1],
        [1, 1, 1],
        [1, 1, 1]
    ], dtype=bool)
    
    # tp = 2 (0,0), (0,1)
    # fp = 1 (1,0)
    # fn = 1 (2,2)
    # tn = 5 
    
    metrics = pixel_metrics(pred_mask, gt_mask, fov_mask)
    
    assert np.isclose(metrics["dice"], 2 * 2 / (2 * 2 + 1 + 1))
    assert np.isclose(metrics["sensitivity"], 2 / 3)
    assert np.isclose(metrics["specificity"], 5 / 6)
    assert np.isclose(metrics["accuracy"], 7 / 9)

def test_pixel_metrics_with_auc():
    pred_mask = np.array([1, 1, 0, 0]).astype(np.uint8)
    gt_mask = np.array([1, 0, 1, 0]).astype(bool)
    fov_mask = np.array([1, 1, 1, 1]).astype(bool)
    prob_mask = np.array([0.9, 0.8, 0.4, 0.1]).astype(np.float32)
    
    metrics = pixel_metrics(pred_mask, gt_mask, fov_mask, prob_mask)
    assert "auc" in metrics
    assert metrics["auc"] >= 0.0 and metrics["auc"] <= 1.0

def test_pixel_metrics_fov():
    pred_mask = np.ones((3, 3), dtype=np.uint8)
    gt_mask = np.zeros((3, 3), dtype=bool)
    fov_mask = np.zeros((3, 3), dtype=bool)
    fov_mask[0, 0] = True
    
    metrics = pixel_metrics(pred_mask, gt_mask, fov_mask)
    # Inside FOV: tp=0, fp=1, tn=0, fn=0
    assert metrics["dice"] == 0.0
    assert metrics["sensitivity"] == 0.0
    assert metrics["specificity"] == 0.0
