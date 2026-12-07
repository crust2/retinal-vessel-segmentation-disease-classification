import pytest
import numpy as np
from src.preprocessing import compute_fov_mask, apply_clahe, normalize_in_fov, preprocess_fundus_image

def test_compute_fov_mask():
    image = np.zeros((100, 100, 3), dtype=np.uint8)
    image[25:75, 25:75, :] = 255
    fov = compute_fov_mask(image, threshold=20, radius=2)
    assert fov.shape == (100, 100)
    assert fov.dtype == bool
    assert fov[50, 50] == True
    assert fov[10, 10] == False

def test_preprocess_fundus_image_shape():
    image = np.random.randint(0, 256, (64, 64, 3), dtype=np.uint8)
    processed, fov = preprocess_fundus_image(image)
    assert processed.shape == (64, 64)
    assert processed.dtype == np.float32
    assert fov.shape == (64, 64)
    assert fov.dtype == bool

def test_preprocess_zero_background():
    image = np.zeros((64, 64, 3), dtype=np.uint8)
    image[20:40, 20:40, :] = 255
    processed, fov = preprocess_fundus_image(image)
    assert np.all(processed[~fov] == 0)

def test_preprocess_invalid_input():
    image = np.random.randint(0, 256, (64, 64), dtype=np.uint8) # 2D instead of 3D
    with pytest.raises(ValueError):
        preprocess_fundus_image(image)

def test_normalize_in_fov_constant():
    image = np.ones((64, 64), dtype=np.uint8) * 100
    fov = np.ones((64, 64), dtype=bool)
    norm = normalize_in_fov(image, fov)
    assert np.allclose(norm, 0, atol=1e-5)
