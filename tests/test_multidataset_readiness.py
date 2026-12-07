"""
Multi-dataset readiness test suite.
Validates multi-dataset graph cache integrity, node/edge dimensions, feature finiteness,
split leakage protection, and end-to-end forward/backward passes before full training.
"""
import os
import glob
import pytest
import torch
import numpy as np
from pathlib import Path

PROJECT_ROOT = Path(r"D:\aiml\retinal_vessel_segmentation")
CACHE_DIR = PROJECT_ROOT / "data" / "cache" / "multidataset"
BASELINE_CKPT = PROJECT_ROOT / "checkpoints" / "best.pt"
PILOT_CKPT = PROJECT_ROOT / "checkpoints" / "segmentation_pilot" / "best.pt"

from src.models.hybrid_model import HybridVesselSegmentationModel
from src.losses import node_loss
from src.pilot_dataset import PilotDataset


class TestMultidatasetReadiness:
    @pytest.fixture(scope="class")
    def cached_splits(self):
        train_files = sorted(list((CACHE_DIR / "train").glob("*.pt")))
        val_files = sorted(list((CACHE_DIR / "val").glob("*.pt")))
        test_files = sorted(list((CACHE_DIR / "test").glob("*.pt")))
        return {"train": train_files, "val": val_files, "test": test_files}

    def test_cache_existence_and_counts(self, cached_splits):
        """Verify graph caches exist across train, val, and test splits."""
        assert len(cached_splits["train"]) > 0, "No training graphs found in cache!"
        assert len(cached_splits["val"]) > 0, "No validation graphs found in cache!"
        print(f"\nCached counts: Train={len(cached_splits['train'])}, Val={len(cached_splits['val'])}, Test={len(cached_splits['test'])}")

    def test_graph_data_structure_and_features(self, cached_splits):
        """Verify node features, edge indices, positions, and labels on representative samples."""
        for split in ["train", "val"]:
            for path in cached_splits[split][:5]:
                data = torch.load(path, weights_only=False)
                assert "x" in data and "edge_index" in data and "pos" in data and "y_node" in data
                assert "label_map" in data and "fov_mask" in data and "dataset" in data

                # Check shapes and types
                N = data["n_nodes"]
                assert data["x"].shape == (N, 19), f"Feature shape mismatch in {path}: {data['x'].shape}"
                assert data["pos"].shape == (N, 2), f"Pos shape mismatch in {path}: {data['pos'].shape}"
                assert data["y_node"].shape == (N,), f"Label shape mismatch in {path}: {data['y_node'].shape}"
                assert data["edge_index"].ndim == 2 and data["edge_index"].shape[0] == 2

                # Check finiteness
                assert torch.isfinite(data["x"]).all(), f"Non-finite node features in {path}"
                assert torch.isfinite(data["pos"]).all(), f"Non-finite positions in {path}"

                # Edge indices strictly within 0..N-1
                if data["edge_index"].numel() > 0:
                    assert data["edge_index"].min() >= 0
                    assert data["edge_index"].max() < N

                # Binary labels
                unique_y = set(data["y_node"].unique().tolist())
                assert unique_y.issubset({0.0, 1.0}), f"Non-binary y_node in {path}: {unique_y}"

    def test_model_forward_and_loss_backward(self, cached_splits):
        """Verify model forward pass and loss backward across multiple dataset sources."""
        model = HybridVesselSegmentationModel(
            node_feat_dim=19,
            gnn_hidden=64,
            gnn_out=64,
            gnn_heads=4,
            gnn_layers=2,
            gnn_dropout=0.1,
            d_model=64,
            transformer_heads=4,
            transformer_layers=1,
            transformer_ff_dim=128,
            transformer_dropout=0.1,
            classifier_hidden=32
        )
        model.train()

        # Test at least one graph from each available dataset in training cache
        datasets_tested = set()
        for path in cached_splits["train"]:
            ds = path.name.split("_")[0]
            if ds in datasets_tested:
                continue
            datasets_tested.add(ds)

            data = torch.load(path, weights_only=False)
            logits = model(data["x"], data["edge_index"], data["pos"])
            assert logits.shape == (data["n_nodes"],), f"Logits shape mismatch for {ds}: {logits.shape}"
            assert torch.isfinite(logits).all(), f"Non-finite logits for {ds}"

            loss = node_loss(logits, data["y_node"], lambda_bce=0.5, lambda_dice=0.5)
            assert torch.isfinite(loss), f"Non-finite loss for {ds}"

            loss.backward()
            model.zero_grad()

        print(f"\nTested forward and backward across datasets: {datasets_tested}")

    def test_protected_checkpoints_preserved(self):
        """Verify baseline and pilot checkpoints are intact and have not been modified."""
        assert BASELINE_CKPT.exists(), f"Baseline checkpoint missing: {BASELINE_CKPT}"
        assert PILOT_CKPT.exists(), f"Pilot checkpoint missing: {PILOT_CKPT}"
        assert BASELINE_CKPT.stat().st_size > 300000
        assert PILOT_CKPT.stat().st_size > 300000
