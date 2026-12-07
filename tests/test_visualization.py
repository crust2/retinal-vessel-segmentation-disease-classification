import pytest
import numpy as np
from src.visualization import safe_image_for_display, render_slic_boundaries


def test_safe_image_for_display_none():
    assert safe_image_for_display(None) is None


def test_safe_image_for_display_uint8_rgb():
    # Should preserve exact values and dtype without modification
    rgb = np.random.randint(0, 256, (64, 64, 3), dtype=np.uint8)
    out = safe_image_for_display(rgb)
    assert out.dtype == np.uint8
    assert np.array_equal(rgb, out)


def test_safe_image_for_display_float_valid():
    # Floating point array in [0.0, 1.0] should remain strictly in [0.0, 1.0]
    flt = np.random.uniform(0.1, 0.9, (64, 64, 3)).astype(np.float32)
    out = safe_image_for_display(flt)
    assert out.dtype == np.float32
    assert out.min() >= 0.0
    assert out.max() <= 1.0
    assert np.allclose(flt, out, atol=1e-5)


def test_safe_image_for_display_float_standardized():
    # Standardized array with negative and >1 values (like proc_img)
    flt = np.random.randn(64, 64).astype(np.float32) * 2.0  # min ~ -6, max ~ +6
    out = safe_image_for_display(flt)
    assert out.min() >= 0.0
    assert out.max() <= 1.0
    assert np.all(np.isfinite(out))


def test_safe_image_for_display_with_fov_mask():
    flt = np.random.randn(64, 64).astype(np.float32)
    mask = np.zeros((64, 64), dtype=bool)
    mask[16:48, 16:48] = True
    flt[~mask] = 0.0

    out = safe_image_for_display(flt, mask=mask)
    assert out.min() >= 0.0
    assert out.max() <= 1.0
    assert np.all(out[~mask] == 0.0)


def test_safe_image_for_display_bool_mask():
    mask = np.zeros((64, 64), dtype=bool)
    mask[20:40, 20:40] = True
    out = safe_image_for_display(mask)
    assert out.dtype == np.uint8
    assert set(np.unique(out)).issubset({0, 255})


def test_safe_image_for_display_binary_integer_mask():
    mask = np.zeros((64, 64), dtype=np.uint8)
    mask[20:40, 20:40] = 1
    out = safe_image_for_display(mask)
    assert out.dtype == np.uint8
    assert set(np.unique(out)).issubset({0, 255})


def test_safe_image_for_display_label_map():
    # Multi-label integer map (superpixel IDs)
    labels = np.random.randint(-1, 100, (64, 64), dtype=np.int32)
    out = safe_image_for_display(labels)
    # Must convert to a 3-channel RGB image, NOT raw intensity integers
    assert out.ndim == 3
    assert out.shape[2] == 3
    assert out.min() >= 0.0
    assert out.max() <= 1.0


def test_safe_image_for_display_non_finite():
    arr = np.array([np.nan, np.inf, -np.inf, 0.25, 0.75], dtype=np.float32)
    out = safe_image_for_display(arr)
    assert np.all(np.isfinite(out))
    assert out.min() >= 0.0
    assert out.max() <= 1.0


def test_safe_image_for_display_constant():
    arr = np.ones((32, 32), dtype=np.float32) * 5.0
    out = safe_image_for_display(arr)
    assert np.all(np.isfinite(out))
    assert out.min() >= 0.0
    assert out.max() <= 1.0


def test_render_slic_boundaries_with_standardized_input():
    # Simulates proc_img from preprocess_fundus_image
    proc_img = np.random.randn(100, 100).astype(np.float32) * 2.5
    fov = np.ones((100, 100), dtype=bool)
    labels = np.random.randint(0, 50, (100, 100), dtype=np.int32)

    slic_img = render_slic_boundaries(proc_img, labels, fov_mask=fov, color=(1, 1, 0), mode="thin")
    assert slic_img.shape == (100, 100, 3)
    assert slic_img.dtype == np.float32
    assert np.all(np.isfinite(slic_img))
    assert slic_img.min() >= 0.0
    assert slic_img.max() <= 1.0
