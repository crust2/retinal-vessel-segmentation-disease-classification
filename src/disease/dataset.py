"""ODIR-5K paired-eye dataset loader.

Loads paired left/right fundus images for each patient along with
multi-label disease annotations. Supports patient-level stratified
splitting for train/validation.
"""

import os
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset

from . import CATEGORIES


class ODIR5KDataset(Dataset):
    """Dataset for ODIR-5K paired-eye disease classification.

    Each sample is a patient with left-eye image, right-eye image,
    and an 8-dimensional multi-label vector.

    Args:
        dataframe: Pandas DataFrame with patient annotations.
        image_dir: Path to the directory containing fundus images.
        transform: Optional torchvision transform for images.
        categories: List of category column names.
    """

    def __init__(
        self,
        dataframe: pd.DataFrame,
        image_dir: str,
        transform=None,
        categories: list[str] = CATEGORIES,
    ):
        self.df = dataframe.reset_index(drop=True)
        self.image_dir = Path(image_dir)
        self.transform = transform
        self.categories = categories

        # Pre-validate that all image files exist
        self._missing_files = []
        for idx, row in self.df.iterrows():
            left_path = self.image_dir / row["Left-Fundus"]
            right_path = self.image_dir / row["Right-Fundus"]
            if not left_path.exists():
                self._missing_files.append((idx, row["Left-Fundus"], "left"))
            if not right_path.exists():
                self._missing_files.append((idx, row["Right-Fundus"], "right"))

        if self._missing_files:
            raise FileNotFoundError(
                f"{len(self._missing_files)} image file(s) not found. "
                f"First 5: {self._missing_files[:5]}"
            )

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> dict:
        """Load a paired-eye sample.

        Returns:
            Dictionary with keys:
                - 'left_image': Tensor [3, H, W]
                - 'right_image': Tensor [3, H, W]
                - 'labels': Tensor [num_classes] (float, multi-label)
                - 'patient_id': int
                - 'left_filename': str
                - 'right_filename': str
        """
        row = self.df.iloc[idx]

        left_path = self.image_dir / row["Left-Fundus"]
        right_path = self.image_dir / row["Right-Fundus"]

        try:
            left_img = Image.open(left_path).convert("RGB")
        except Exception as e:
            raise IOError(
                f"Failed to load left image '{left_path}' for patient "
                f"{row['ID']}: {e}"
            ) from e

        try:
            right_img = Image.open(right_path).convert("RGB")
        except Exception as e:
            raise IOError(
                f"Failed to load right image '{right_path}' for patient "
                f"{row['ID']}: {e}"
            ) from e

        if self.transform:
            left_img = self.transform(left_img)
            right_img = self.transform(right_img)

        labels = torch.tensor(
            [float(row[c]) for c in self.categories], dtype=torch.float32
        )

        return {
            "left_image": left_img,
            "right_image": right_img,
            "labels": labels,
            "patient_id": int(row["ID"]),
            "left_filename": row["Left-Fundus"],
            "right_filename": row["Right-Fundus"],
        }


def load_annotations(excel_path: str) -> pd.DataFrame:
    """Load and validate the ODIR-5K annotation spreadsheet.

    Args:
        excel_path: Path to data.xlsx.

    Returns:
        Validated DataFrame with all required columns.

    Raises:
        ValueError: If required columns are missing or labels are invalid.
    """
    df = pd.read_excel(excel_path)

    required_cols = [
        "ID", "Patient Age", "Patient Sex",
        "Left-Fundus", "Right-Fundus",
        "Left-Diagnostic Keywords", "Right-Diagnostic Keywords",
    ] + CATEGORIES

    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    # Check that every row has at least one label
    label_sums = df[CATEGORIES].sum(axis=1)
    zero_label_rows = label_sums[label_sums == 0]
    if len(zero_label_rows) > 0:
        raise ValueError(
            f"{len(zero_label_rows)} patients have no labels. "
            f"IDs: {df.loc[zero_label_rows.index, 'ID'].tolist()[:10]}"
        )

    # Check for null filenames
    null_left = df["Left-Fundus"].isna().sum()
    null_right = df["Right-Fundus"].isna().sum()
    if null_left > 0 or null_right > 0:
        raise ValueError(
            f"Null filenames found: {null_left} left, {null_right} right"
        )

    return df


def patient_stratified_split(
    df: pd.DataFrame,
    val_ratio: float = 0.2,
    seed: int = 42,
    categories: list[str] = CATEGORIES,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split patients into train/val sets with stratification.

    Splits by patient ID ensuring both eyes of the same patient stay
    together. Uses the primary (first positive) label for stratification.

    Args:
        df: Full annotation DataFrame.
        val_ratio: Fraction of patients for validation.
        seed: Random seed for reproducibility.
        categories: Label column names.

    Returns:
        Tuple of (train_df, val_df).
    """
    from sklearn.model_selection import StratifiedShuffleSplit

    # Use primary label (first positive category) for stratification
    primary_labels = []
    for _, row in df.iterrows():
        for cat in categories:
            if row[cat] == 1:
                primary_labels.append(cat)
                break
        else:
            primary_labels.append("unknown")

    splitter = StratifiedShuffleSplit(
        n_splits=1, test_size=val_ratio, random_state=seed
    )
    train_idx, val_idx = next(splitter.split(df, primary_labels))

    train_df = df.iloc[train_idx].copy()
    val_df = df.iloc[val_idx].copy()

    return train_df, val_df


def verify_images_exist(
    df: pd.DataFrame, image_dir: str
) -> tuple[list[str], list[str]]:
    """Verify that all referenced image files exist on disk.

    Args:
        df: Annotation DataFrame.
        image_dir: Path to image directory.

    Returns:
        Tuple of (missing_left_files, missing_right_files).
    """
    image_dir = Path(image_dir)
    missing_left = []
    missing_right = []

    for _, row in df.iterrows():
        left_path = image_dir / row["Left-Fundus"]
        right_path = image_dir / row["Right-Fundus"]
        if not left_path.exists():
            missing_left.append(row["Left-Fundus"])
        if not right_path.exists():
            missing_right.append(row["Right-Fundus"])

    return missing_left, missing_right
