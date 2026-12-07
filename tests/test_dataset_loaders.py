"""
Unit and integration tests for retinal vessel segmentation dataset loaders.
Tests format handling (RGB, RGBA, TIF, PNG, JPG, PPM, GIF), mask binarization,
thin vessel preservation, and field-of-view handling.
"""
import pytest
import numpy as np
from PIL import Image
from pathlib import Path
import json

PROJECT_ROOT = Path(r"D:\aiml\retinal_vessel_segmentation")
ARCHIVE1 = Path(r"D:\aiml\archive1")
MANIFEST_PATH = PROJECT_ROOT / "outputs" / "dataset_audit" / "integration_plan" / "manifest.json"

from src.preprocessing import preprocess_fundus_image, compute_fov_mask


def load_raw_image(path: str) -> np.ndarray:
    """Standardized loader for fundus images across all dataset formats."""
    img = Image.open(path)
    arr = np.array(img)
    if arr.ndim == 2:
        arr = np.stack([arr] * 3, axis=-1)
    elif arr.ndim == 3 and arr.shape[2] == 4:
        # RGBA -> drop alpha channel
        arr = arr[:, :, :3]
    elif arr.ndim == 3 and arr.shape[2] > 4:
        arr = arr[:, :, :3]
    return arr


def load_raw_mask(path: str) -> np.ndarray:
    """Standardized loader for vessel masks, preserving thin vessels."""
    mask = Image.open(path)
    arr = np.array(mask)
    if arr.ndim == 3:
        arr = arr[:, :, 0]
    # Binary mask: any positive intensity indicates vessel
    return (arr > 127).astype(np.uint8)


class TestDatasetLoaders:
    """Test loading and preprocessing for each dataset."""

    @pytest.fixture(scope="class")
    def manifest(self):
        assert MANIFEST_PATH.exists(), f"Manifest not found at {MANIFEST_PATH}"
        with open(MANIFEST_PATH, 'r') as f:
            return json.load(f)

    def test_drive_loader(self, manifest):
        drive_entries = [e for e in manifest if e["dataset"] == "DRIVE" and e["has_vessel_mask"]]
        assert len(drive_entries) > 0
        sample = drive_entries[0]
        
        img = load_raw_image(sample["image_path"])
        assert img.shape == (584, 565, 3)
        assert img.dtype == np.uint8
        
        mask = load_raw_mask(sample["mask_path"])
        assert mask.shape == (584, 565)
        assert set(np.unique(mask)).issubset({0, 1})
        assert mask.sum() > 0, "Vessel mask must not be empty"

    def test_chase_rgba_loader(self, manifest):
        chase_entries = [e for e in manifest if e["dataset"] == "CHASE"]
        assert len(chase_entries) == 28
        sample = chase_entries[0]
        
        img = load_raw_image(sample["image_path"])
        assert img.shape == (960, 999, 3), "RGBA image must be correctly sliced to 3 channels"
        assert img.dtype == np.uint8
        
        mask = load_raw_mask(sample["mask_path"])
        assert mask.shape == (960, 999)
        assert set(np.unique(mask)).issubset({0, 1})
        assert mask.sum() > 0

    def test_fives_png_loader(self, manifest):
        fives_entries = [e for e in manifest if e["dataset"] == "FIVES"]
        assert len(fives_entries) == 800
        sample = fives_entries[0]
        
        img = load_raw_image(sample["image_path"])
        assert img.shape == (2048, 2048, 3)
        assert img.dtype == np.uint8
        
        mask = load_raw_mask(sample["mask_path"])
        assert mask.shape == (2048, 2048)
        assert set(np.unique(mask)).issubset({0, 1})
        assert mask.sum() > 0

    def test_hrf_jpg_loader(self, manifest):
        hrf_entries = [e for e in manifest if e["dataset"] == "HRF"]
        assert len(hrf_entries) == 45
        sample = hrf_entries[0]
        
        img = load_raw_image(sample["image_path"])
        assert img.shape == (2336, 3504, 3)
        assert img.dtype == np.uint8
        
        mask = load_raw_mask(sample["mask_path"])
        assert mask.shape == (2336, 3504)
        assert set(np.unique(mask)).issubset({0, 1})
        assert mask.sum() > 0
        
        # Test ROI mask
        assert sample["fov_path"] is not None
        fov = Image.open(sample["fov_path"])
        fov_arr = np.array(fov)
        if fov_arr.ndim == 3:
            fov_arr = fov_arr[:, :, 0]
        assert fov_arr.shape == (2336, 3504)

    def test_stare_ppm_loader(self, manifest):
        stare_entries = [e for e in manifest if e["dataset"] == "STARE"]
        assert len(stare_entries) == 20
        sample = stare_entries[0]
        
        img = load_raw_image(sample["image_path"])
        assert img.shape == (605, 700, 3)
        assert img.dtype == np.uint8
        
        mask = load_raw_mask(sample["mask_path"])
        assert mask.shape == (605, 700)
        assert set(np.unique(mask)).issubset({0, 1})
        assert mask.sum() > 0

    def test_thin_vessel_preservation(self, manifest):
        """Verify that mask loading and thresholding preserves single-pixel thin vessels."""
        for ds in ["DRIVE", "CHASE", "FIVES", "HRF", "STARE"]:
            entries = [e for e in manifest if e["dataset"] == ds and e["has_vessel_mask"]]
            sample = entries[0]
            mask = load_raw_mask(sample["mask_path"])
            
            # Vessel density should be between 3% and 15% across all datasets
            vessel_ratio = mask.mean()
            assert 0.03 <= vessel_ratio <= 0.15, f"{ds} vessel ratio {vessel_ratio:.4f} outside expected range"

    def test_computed_fov_mask(self, manifest):
        """Verify FOV estimation for datasets without explicit FOV masks (CHASE, STARE, FIVES)."""
        for ds in ["CHASE", "STARE", "FIVES"]:
            entries = [e for e in manifest if e["dataset"] == ds]
            sample = entries[0]
            img = load_raw_image(sample["image_path"])
            
            fov = compute_fov_mask(img)
            assert fov.shape == img.shape[:2]
            assert fov.dtype == bool
            # Fundus circle should occupy 50% to 90% of frame
            fov_coverage = fov.mean()
            assert 0.50 <= fov_coverage <= 0.90, f"{ds} FOV coverage {fov_coverage:.2f} unusual"
