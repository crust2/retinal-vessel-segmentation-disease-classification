"""Tests for disease classification trainer, checkpointing, and resumption."""

import json
from pathlib import Path

import pytest
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from src.disease import CATEGORIES
from src.disease.model import PairedEyeClassifier
from src.disease.trainer import DiseaseTrainer


class DummyDataset(Dataset):
    """Synthetic dataset for fast trainer unit tests."""

    def __init__(self, size: int = 4):
        self.size = size

    def __len__(self):
        return self.size

    def __getitem__(self, idx):
        return {
            "left_image": torch.randn(3, 64, 64),
            "right_image": torch.randn(3, 64, 64),
            "labels": torch.zeros(8, dtype=torch.float32),
            "patient_id": idx,
        }


class TestDiseaseTrainer:
    """Test trainer execution, checkpointing, and resuming."""

    @pytest.fixture
    def setup_trainer(self, tmp_path):
        """Build lightweight trainer with dummy data."""
        # Lightweight model for tests
        model = PairedEyeClassifier(
            encoder_name="efficientnet_b0",
            pretrained=False,
            encoder_dim=1280,
            fusion_dim=64,
            num_classes=8,
            dropout=0.0,
        )

        train_ds = DummyDataset(size=4)
        val_ds = DummyDataset(size=2)
        train_loader = DataLoader(train_ds, batch_size=2)
        val_loader = DataLoader(val_ds, batch_size=2)

        criterion = nn.BCEWithLogitsLoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

        trainer = DiseaseTrainer(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            criterion=criterion,
            optimizer=optimizer,
            device=torch.device("cpu"),
            checkpoint_dir=str(tmp_path / "checkpoints"),
            categories=CATEGORIES,
        )
        return trainer, tmp_path / "checkpoints"

    def test_train_and_checkpoint_creation(self, setup_trainer):
        """Trainer should execute epochs and write all checkpoint artifacts."""
        trainer, ckpt_dir = setup_trainer

        history = trainer.train(num_epochs=1, start_epoch=1)

        assert "train_loss" in history
        assert len(history["train_loss"]) == 1
        assert (ckpt_dir / "last.pt").exists()
        assert (ckpt_dir / "best.pt").exists()
        assert (ckpt_dir / "history.json").exists()
        assert (ckpt_dir / "loss_curves.png").exists()
        assert (ckpt_dir / "train.log").exists()

        with open(ckpt_dir / "history.json", "r", encoding="utf-8") as f:
            saved_hist = json.load(f)
        assert len(saved_hist["train_loss"]) == 1

    def test_resume_training(self, setup_trainer):
        """Trainer should resume from existing checkpoint and continue."""
        trainer, ckpt_dir = setup_trainer

        # Train epoch 1
        trainer.train(num_epochs=1, start_epoch=1)
        assert (ckpt_dir / "last.pt").exists()

        # Build second trainer instance to resume
        model2 = PairedEyeClassifier(
            encoder_name="efficientnet_b0",
            pretrained=False,
            encoder_dim=1280,
            fusion_dim=64,
            num_classes=8,
            dropout=0.0,
        )
        train_loader = DataLoader(DummyDataset(size=4), batch_size=2)
        val_loader = DataLoader(DummyDataset(size=2), batch_size=2)
        optimizer2 = torch.optim.Adam(model2.parameters(), lr=1e-3)

        trainer2 = DiseaseTrainer(
            model=model2,
            train_loader=train_loader,
            val_loader=val_loader,
            criterion=nn.BCEWithLogitsLoss(),
            optimizer=optimizer2,
            device=torch.device("cpu"),
            checkpoint_dir=str(ckpt_dir),
            categories=CATEGORIES,
        )

        next_epoch = trainer2.resume(str(ckpt_dir / "last.pt"))
        assert next_epoch == 2

        # Train epoch 2
        history2 = trainer2.train(num_epochs=2, start_epoch=next_epoch)
        assert len(history2["train_loss"]) == 2
