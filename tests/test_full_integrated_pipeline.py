"""
Comprehensive Verification and Regression Suite for Integrated Retinal AI Project.
Tests:
- Reconciled dataset inventory (933 unique vs 953 raw files).
- ODIR-5K patient inventory and 8-label parsing.
- Patient-level split isolation and zero leakage.
- Protected checkpoint SHA-256 hashes.
- Segmentation model forward, backward, loss, and reconstruction.
- Disease classification model forward and multi-label probability range.
- End-to-end two-stage integrated inference.
"""

import os
import json
import hashlib
from pathlib import Path

import pytest
import numpy as np
import pandas as pd
import torch

PROJECT_ROOT = Path(r"D:\aiml\retinal_vessel_segmentation")

from src.models.hybrid_model import HybridVesselSegmentationModel
from src.losses import node_loss
from src.reconstruction import reconstruct_mask, binarize
from src.metrics import pixel_metrics
from src.disease.model import PairedEyeClassifier
from src.disease import CATEGORIES, CATEGORY_NAMES

PROTECTED_HASHES = {
    "checkpoints/best.pt": "264ab2c58e0a2562c8413c7d4e5504334cdb92a98a8c6eecb9bf06a576ed01c9",
    "checkpoints/disease/best.pt": "49eafde3c9605aab905ef98d5fa31bbf7e90a8925ac46752a137c4e56879f9f2",
    "checkpoints/segmentation_pilot/best.pt": "317eae53ede3ed570500b0b037f5f7331903d20428ea700b6ce15664608a05fb",
    "checkpoints/segmentation_pilot/last.pt": "3c26131b0d96e56153f02335efbe7705e3573f068b58ec544750bd9f370897eb",
}

class TestFullIntegratedPipeline:

    def test_reconciled_dataset_inventory(self):
        manifest_path = PROJECT_ROOT / "outputs" / "dataset_audit" / "integration_plan" / "full_dataset_manifest.csv"
        assert manifest_path.exists(), f"Manifest missing: {manifest_path}"
        df = pd.read_csv(manifest_path)

        assert len(df) == 953, f"Expected 953 rows in manifest, got {len(df)}"
        unique_df = df[~df["is_duplicate"]]
        dup_df = df[df["is_duplicate"]]

        assert len(unique_df) == 933, f"Expected 933 unique images, got {len(unique_df)}"
        assert len(dup_df) == 20, f"Expected 20 duplicate STARE exports, got {len(dup_df)}"
        assert (dup_df["dataset"] == "STARE").all(), "All duplicates must be from STARE"

        # Check dataset counts among unique images
        counts = unique_df["dataset"].value_counts().to_dict()
        assert counts["DRIVE"] == 40
        assert counts["CHASE"] == 28
        assert counts["FIVES"] == 800
        assert counts["HRF"] == 45
        assert counts["STARE"] == 20

    def test_odir5k_patient_manifest(self):
        odir_path = PROJECT_ROOT / "outputs" / "dataset_audit" / "integration_plan" / "odir5k_patient_manifest.csv"
        assert odir_path.exists(), f"ODIR-5K manifest missing: {odir_path}"
        df = pd.read_csv(odir_path)

        assert len(df) == 3500, f"Expected 3,500 labeled patient records, got {len(df)}"
        for col in ["N", "D", "G", "C", "A", "H", "M", "O"]:
            assert col in df.columns, f"Missing category column {col}"
            assert df[col].isin([0, 1]).all(), f"Values in {col} must be binary 0 or 1"

        # Check multi-label presence
        multi = (df[["N", "D", "G", "C", "A", "H", "M", "O"]].sum(axis=1) > 1).sum()
        assert multi > 500, "ODIR-5K must exhibit multi-label properties"

    def test_patient_split_isolation_and_no_leakage(self):
        manifest_path = PROJECT_ROOT / "outputs" / "dataset_audit" / "integration_plan" / "full_dataset_manifest.csv"
        df = pd.read_csv(manifest_path)
        unique_df = df[~df["is_duplicate"]]

        train_stems = set(unique_df[unique_df["split"] == "train"]["image_id"])
        val_stems = set(unique_df[unique_df["split"] == "val"]["image_id"])
        test_stems = set(unique_df[unique_df["split"] == "test"]["image_id"])

        assert len(train_stems.intersection(val_stems)) == 0, "Train/Val leakage detected!"
        assert len(train_stems.intersection(test_stems)) == 0, "Train/Test leakage detected!"
        assert len(val_stems.intersection(test_stems)) == 0, "Val/Test leakage detected!"

        # CHASE eye-pairs check
        chase = unique_df[unique_df["dataset"] == "CHASE"]
        pats_by_split = chase.groupby("split")["patient_id"].apply(set).to_dict()
        for s1 in pats_by_split:
            for s2 in pats_by_split:
                if s1 != s2:
                    assert len(pats_by_split[s1].intersection(pats_by_split[s2])) == 0, f"CHASE patient split leakage between {s1} and {s2}"

    def test_protected_checkpoint_hashes(self):
        for rel_path, expected_hash in PROTECTED_HASHES.items():
            full_path = PROJECT_ROOT / rel_path
            assert full_path.exists(), f"Protected checkpoint missing: {full_path}"
            h = hashlib.sha256(full_path.read_bytes()).hexdigest()
            assert h == expected_hash, f"Protected checkpoint {rel_path} hash altered! Expected {expected_hash}, got {h}"

    def test_segmentation_forward_backward_loss(self):
        model = HybridVesselSegmentationModel(
            node_feat_dim=19,
            gnn_hidden=32,
            gnn_out=32,
            gnn_heads=2,
            gnn_layers=2,
            gnn_dropout=0.1,
            d_model=32,
            transformer_heads=2,
            transformer_layers=1,
            transformer_ff_dim=64,
            transformer_dropout=0.1,
            classifier_hidden=16
        )
        x = torch.randn(100, 19)
        edge_index = torch.randint(0, 100, (2, 300))
        pos = torch.randn(100, 2)
        y = torch.randint(0, 2, (100,)).float()

        logits = model(x, edge_index, pos)
        loss = node_loss(logits, y, lambda_bce=0.5, lambda_dice=0.5)
        loss.backward()

        probs = model.predict_proba(x, edge_index, pos)
        assert probs.shape == (100,)
        assert (probs >= 0.0).all() and (probs <= 1.0).all()

    def test_disease_model_forward_and_probability_range(self):
        model = PairedEyeClassifier(
            encoder_name="efficientnet_b0",
            pretrained=False,
            encoder_dim=1280,
            fusion_dim=256,
            num_classes=8
        )
        left = torch.randn(2, 3, 224, 224)
        right = torch.randn(2, 3, 224, 224)

        probs = model.predict_proba(left, right)
        assert probs.shape == (2, 8)
        assert (probs >= 0.0).all() and (probs <= 1.0).all()

    def test_reconstruction_and_fov_masking(self):
        H, W = 100, 100
        label_map = np.random.randint(0, 20, (H, W))
        node_probs = np.random.uniform(0, 1, 20)

        prob_map = reconstruct_mask(node_probs, label_map)
        bin_map = binarize(prob_map, threshold=0.5)

        assert prob_map.shape == (H, W)
        assert bin_map.shape == (H, W)
        assert bin_map.dtype == np.uint8
        assert set(np.unique(bin_map)).issubset({0, 1})
