"""Tests for ODIR-5K dataset loading, splitting, and integrity."""

import os

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image

from src.disease import CATEGORIES
from src.disease.dataset import (
    ODIR5KDataset,
    load_annotations,
    patient_stratified_split,
    verify_images_exist,
)
from src.disease.transforms import get_val_transforms
from src.disease.utils import compute_class_weights


# Path to the real ODIR-5K dataset
EXCEL_PATH = r"D:\aiml\archive\ODIR-5K\ODIR-5K\data.xlsx"
TRAIN_DIR = r"D:\aiml\archive\ODIR-5K\ODIR-5K\Training Images"

# Skip all tests if the dataset is not available
DATASET_AVAILABLE = os.path.exists(EXCEL_PATH) and os.path.exists(TRAIN_DIR)
skip_if_no_dataset = pytest.mark.skipif(
    not DATASET_AVAILABLE, reason="ODIR-5K dataset not found"
)


class TestAnnotationLoading:
    """Test annotation file loading and validation."""

    @skip_if_no_dataset
    def test_load_annotations(self):
        """Should load all 3500 patient records."""
        df = load_annotations(EXCEL_PATH)
        assert len(df) == 3500

    @skip_if_no_dataset
    def test_required_columns_present(self):
        """All required columns must be present."""
        df = load_annotations(EXCEL_PATH)
        for col in ["ID", "Left-Fundus", "Right-Fundus"] + CATEGORIES:
            assert col in df.columns

    @skip_if_no_dataset
    def test_no_null_filenames(self):
        """No null filenames allowed."""
        df = load_annotations(EXCEL_PATH)
        assert df["Left-Fundus"].isna().sum() == 0
        assert df["Right-Fundus"].isna().sum() == 0

    @skip_if_no_dataset
    def test_all_patients_have_labels(self):
        """Every patient must have at least one positive label."""
        df = load_annotations(EXCEL_PATH)
        label_sums = df[CATEGORIES].sum(axis=1)
        assert (label_sums > 0).all()

    @skip_if_no_dataset
    def test_unique_patient_ids(self):
        """All patient IDs must be unique."""
        df = load_annotations(EXCEL_PATH)
        assert df["ID"].nunique() == len(df)

    def test_load_invalid_path_raises(self):
        """Loading from nonexistent path should raise."""
        with pytest.raises(Exception):
            load_annotations("nonexistent_file.xlsx")


class TestImageVerification:
    """Test that all images referenced in annotations exist on disk."""

    @skip_if_no_dataset
    def test_all_images_exist(self):
        """Every image filename in the spreadsheet must exist on disk."""
        df = load_annotations(EXCEL_PATH)
        missing_left, missing_right = verify_images_exist(df, TRAIN_DIR)
        assert len(missing_left) == 0, f"Missing left images: {missing_left[:5]}"
        assert len(missing_right) == 0, f"Missing right images: {missing_right[:5]}"


class TestPatientSplit:
    """Test patient-level stratified splitting."""

    @skip_if_no_dataset
    def test_split_sizes(self):
        """80/20 split should produce ~2800/700 patients."""
        df = load_annotations(EXCEL_PATH)
        train_df, val_df = patient_stratified_split(df, val_ratio=0.2, seed=42)
        assert len(train_df) == 2800
        assert len(val_df) == 700
        assert len(train_df) + len(val_df) == len(df)

    @skip_if_no_dataset
    def test_no_patient_leakage(self):
        """No patient ID should appear in both train and val sets."""
        df = load_annotations(EXCEL_PATH)
        train_df, val_df = patient_stratified_split(df, val_ratio=0.2, seed=42)
        train_ids = set(train_df["ID"].values)
        val_ids = set(val_df["ID"].values)
        overlap = train_ids & val_ids
        assert len(overlap) == 0, f"Patient leakage! Shared IDs: {overlap}"

    @skip_if_no_dataset
    def test_no_image_leakage(self):
        """No image filename should appear in both splits."""
        df = load_annotations(EXCEL_PATH)
        train_df, val_df = patient_stratified_split(df, val_ratio=0.2, seed=42)
        train_imgs = set(train_df["Left-Fundus"].values) | set(train_df["Right-Fundus"].values)
        val_imgs = set(val_df["Left-Fundus"].values) | set(val_df["Right-Fundus"].values)
        overlap = train_imgs & val_imgs
        assert len(overlap) == 0, f"Image leakage! Shared images: {list(overlap)[:5]}"

    @skip_if_no_dataset
    def test_split_reproducibility(self):
        """Same seed should produce identical splits."""
        df = load_annotations(EXCEL_PATH)
        train1, val1 = patient_stratified_split(df, val_ratio=0.2, seed=42)
        train2, val2 = patient_stratified_split(df, val_ratio=0.2, seed=42)
        assert set(train1["ID"].values) == set(train2["ID"].values)
        assert set(val1["ID"].values) == set(val2["ID"].values)

    @skip_if_no_dataset
    def test_both_eyes_same_split(self):
        """Both eyes of each patient must be in the same split."""
        df = load_annotations(EXCEL_PATH)
        train_df, val_df = patient_stratified_split(df, val_ratio=0.2, seed=42)
        # Each row is one patient with both eyes, so this is guaranteed by design
        for _, row in train_df.iterrows():
            assert row["Left-Fundus"] not in val_df["Left-Fundus"].values
            assert row["Right-Fundus"] not in val_df["Right-Fundus"].values

    @skip_if_no_dataset
    def test_label_distribution_preserved(self):
        """Label distribution should be roughly maintained in both splits."""
        df = load_annotations(EXCEL_PATH)
        train_df, val_df = patient_stratified_split(df, val_ratio=0.2, seed=42)
        for cat in CATEGORIES:
            train_ratio = train_df[cat].mean()
            val_ratio = val_df[cat].mean()
            # Allow 5% absolute deviation for stratification
            assert abs(train_ratio - val_ratio) < 0.05, \
                f"Category {cat}: train={train_ratio:.3f}, val={val_ratio:.3f}"


class TestDatasetLoading:
    """Test the ODIR5KDataset class."""

    @skip_if_no_dataset
    def test_dataset_length(self):
        """Dataset length should match number of patients."""
        df = load_annotations(EXCEL_PATH)
        train_df, _ = patient_stratified_split(df, val_ratio=0.2, seed=42)
        # Use only first 10 patients for speed
        small_df = train_df.head(10)
        transform = get_val_transforms(224)
        dataset = ODIR5KDataset(small_df, TRAIN_DIR, transform=transform)
        assert len(dataset) == 10

    @skip_if_no_dataset
    def test_sample_structure(self):
        """Each sample should contain the expected keys and shapes."""
        df = load_annotations(EXCEL_PATH)
        train_df, _ = patient_stratified_split(df, val_ratio=0.2, seed=42)
        small_df = train_df.head(3)
        transform = get_val_transforms(224)
        dataset = ODIR5KDataset(small_df, TRAIN_DIR, transform=transform)
        sample = dataset[0]

        assert "left_image" in sample
        assert "right_image" in sample
        assert "labels" in sample
        assert "patient_id" in sample
        assert "left_filename" in sample
        assert "right_filename" in sample

        assert sample["left_image"].shape == (3, 224, 224)
        assert sample["right_image"].shape == (3, 224, 224)
        assert sample["labels"].shape == (8,)
        assert sample["labels"].dtype == torch.float32

    @skip_if_no_dataset
    def test_labels_binary(self):
        """All labels should be 0 or 1."""
        df = load_annotations(EXCEL_PATH)
        train_df, _ = patient_stratified_split(df, val_ratio=0.2, seed=42)
        small_df = train_df.head(5)
        transform = get_val_transforms(224)
        dataset = ODIR5KDataset(small_df, TRAIN_DIR, transform=transform)
        for i in range(len(dataset)):
            labels = dataset[i]["labels"]
            assert ((labels == 0) | (labels == 1)).all(), \
                f"Non-binary label found at index {i}: {labels}"


class TestClassWeights:
    """Test class weight computation."""

    @skip_if_no_dataset
    def test_class_weights_shape(self):
        """Should produce 8 weights."""
        df = load_annotations(EXCEL_PATH)
        weights = compute_class_weights(df)
        assert weights.shape == (8,)

    @skip_if_no_dataset
    def test_class_weights_positive(self):
        """All weights should be positive."""
        df = load_annotations(EXCEL_PATH)
        weights = compute_class_weights(df)
        assert (weights > 0).all()

    @skip_if_no_dataset
    def test_rare_classes_higher_weight(self):
        """Rare classes (H, A, M) should have higher weights than common ones (N, D)."""
        df = load_annotations(EXCEL_PATH)
        weights = compute_class_weights(df)
        # H (index 5) is rarest at 2.9%, N (index 0) is most common at 32.6%
        assert weights[5] > weights[0], "H should have higher weight than N"
