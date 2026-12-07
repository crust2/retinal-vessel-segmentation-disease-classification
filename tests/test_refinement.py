"""
Unit tests for the pixel-level guided refinement module.
"""
import pytest
import numpy as np
from src.refinement import guided_filter, extract_vessel_guide, refine_probability_map


def test_guided_filter_output_shape_and_finite():
    H, W = 64, 64
    I = np.random.uniform(0, 1, (H, W)).astype(np.float32)
    p = np.random.uniform(0, 1, (H, W)).astype(np.float32)

    q = guided_filter(I, p, r=2, eps=1e-3)
    assert q.shape == (H, W)
    assert np.isfinite(q).all()


def test_extract_vessel_guide_output():
    H, W = 64, 64
    rgb = np.random.randint(0, 256, (H, W, 3), dtype=np.uint8)
    guide = extract_vessel_guide(rgb)

    assert guide.shape == (H, W)
    assert guide.dtype == np.float32
    assert (guide >= 0.0).all() and (guide <= 1.0).all()


def test_refine_probability_map_bounds_and_fov():
    H, W = 64, 64
    prob_map = np.random.uniform(0.1, 0.9, (H, W)).astype(np.float32)
    rgb = np.random.randint(0, 256, (H, W, 3), dtype=np.uint8)

    # Circular FOV mask
    y, x = np.ogrid[:H, :W]
    dist = np.sqrt((x - 32)**2 + (y - 32)**2)
    fov = dist <= 28

    refined = refine_probability_map(prob_map, rgb, fov, r=2, eps=1e-3, blend_weight=0.85)

    assert refined.shape == (H, W)
    assert (refined >= 0.0).all() and (refined <= 1.0).all()
    # Out of FOV must be strictly 0.0
    assert (refined[~fov] == 0.0).all()


def test_residual_cnn_refinement_head_and_loss():
    import torch
    from src.refinement_cnn import ResidualCNNRefinementHead, compound_refinement_loss

    head = ResidualCNNRefinementHead(in_channels=2, hidden_channels=16)
    guide = torch.rand(2, 1, 64, 64)
    p_gnn = torch.rand(2, 1, 64, 64)
    gt = (torch.rand(2, 1, 64, 64) > 0.85).float()
    fov = torch.ones(2, 1, 64, 64)

    p_ref, logit_ref = head(guide, p_gnn)
    assert p_ref.shape == (2, 1, 64, 64)
    assert logit_ref.shape == (2, 1, 64, 64)
    assert (p_ref >= 0.0).all() and (p_ref <= 1.0).all()

    loss = compound_refinement_loss(p_ref, logit_ref, gt, fov)
    assert torch.isfinite(loss)
    loss.backward()


def test_cldice_metric_properties():
    from src.refinement_cnn import compute_cldice_metric

    # Identical masks
    a = np.zeros((50, 50), bool)
    a[10:40, 25] = True
    assert compute_cldice_metric(a, a) == 1.0

    # Disjoint masks
    b = np.zeros((50, 50), bool)
    b[10:40, 10] = True
    assert compute_cldice_metric(a, b) == 0.0

    # Partially connected
    c = np.zeros((50, 50), bool)
    c[10:40, 25] = True
    c[25, 25:35] = True
    score = compute_cldice_metric(a, c)
    assert 0.0 < score < 1.0

