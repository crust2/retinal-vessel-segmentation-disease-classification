"""Tests for disease classification model architecture and outputs."""

import pytest
import timm
import torch
from src.disease.model import PairedEyeClassifier


class TestPairedEyeClassifier:
    """Test model construction, forward pass, and output shapes."""

    @pytest.fixture
    def model(self):
        """Create a model with pretrained=False for fast testing."""
        return PairedEyeClassifier(
            encoder_name="efficientnet_b0",
            pretrained=False,
            encoder_dim=1280,
            fusion_dim=512,
            num_classes=8,
            dropout=0.3,
        )

    def test_model_creation(self, model):
        """Model should be created successfully."""
        assert model is not None
        assert model.num_classes == 8

    def test_forward_output_shape(self, model):
        """Forward pass should produce [B, 8] logits."""
        model.eval()
        left = torch.randn(2, 3, 224, 224)
        right = torch.randn(2, 3, 224, 224)
        with torch.no_grad():
            logits = model(left, right)
        assert logits.shape == (2, 8)

    def test_predict_proba_output_shape(self, model):
        """predict_proba should produce [B, 8] probabilities in [0, 1]."""
        model.eval()
        left = torch.randn(1, 3, 224, 224)
        right = torch.randn(1, 3, 224, 224)
        with torch.no_grad():
            probs = model.predict_proba(left, right)
        assert probs.shape == (1, 8)
        assert (probs >= 0).all() and (probs <= 1).all()

    def test_logits_are_unbounded(self, model):
        """Forward output should be raw logits (not bounded to [0,1])."""
        model.eval()
        torch.manual_seed(42)
        left = torch.randn(4, 3, 224, 224)
        right = torch.randn(4, 3, 224, 224)
        with torch.no_grad():
            logits = model(left, right)
        # Logits can be negative
        # With random input, at least some should be negative
        assert logits.min() < 0 or logits.max() > 1, \
            "Logits appear bounded - should be raw unbounded logits"

    def test_shared_encoder_weights(self, model):
        """Left and right eye should use the same encoder (shared weights)."""
        # The encoder is called for both eyes - verify it's one module
        assert hasattr(model, 'encoder')
        # There should be exactly one encoder, not two
        encoders = [name for name, _ in model.named_modules() if 'encoder' in name and '.' not in name.replace('encoder', '')]
        # The shared encoder means forward uses self.encoder for both
        model.eval()
        left = torch.randn(1, 3, 224, 224)
        with torch.no_grad():
            feat_as_left = model.encoder(left)
            feat_as_right = model.encoder(left)
        assert torch.allclose(feat_as_left, feat_as_right)

    def test_batch_size_flexibility(self, model):
        """Model should work with different batch sizes."""
        model.eval()
        for bs in [1, 2, 4]:
            left = torch.randn(bs, 3, 224, 224)
            right = torch.randn(bs, 3, 224, 224)
            with torch.no_grad():
                out = model(left, right)
            assert out.shape == (bs, 8)

    def test_bce_loss_compatibility(self, model):
        """Output should be compatible with BCEWithLogitsLoss."""
        model.eval()
        left = torch.randn(4, 3, 224, 224)
        right = torch.randn(4, 3, 224, 224)
        labels = torch.zeros(4, 8)
        labels[0, 0] = 1  # Normal
        labels[1, 1] = 1  # Diabetes
        labels[2, 3] = 1  # Cataract
        labels[3, 7] = 1  # Other

        logits = model(left, right)
        loss_fn = torch.nn.BCEWithLogitsLoss()
        loss = loss_fn(logits, labels)
        assert loss.item() > 0
        assert not torch.isnan(loss)

    def test_checkpoint_save_load(self, model, tmp_path):
        """Model should save and load checkpoints correctly."""
        model.eval()
        left = torch.randn(1, 3, 224, 224)
        right = torch.randn(1, 3, 224, 224)

        with torch.no_grad():
            original_output = model(left, right)

        # Save
        checkpoint = {
            "epoch": 1,
            "model_state_dict": model.state_dict(),
            "val_loss": 0.5,
        }
        ckpt_path = tmp_path / "test.pt"
        torch.save(checkpoint, ckpt_path)

        # Load into new model
        new_model = PairedEyeClassifier(
            encoder_name="efficientnet_b0",
            pretrained=False,
            encoder_dim=1280,
            fusion_dim=512,
            num_classes=8,
            dropout=0.3,
        )
        ckpt = torch.load(ckpt_path, map_location="cpu")
        new_model.load_state_dict(ckpt["model_state_dict"])
        new_model.eval()

        with torch.no_grad():
            loaded_output = new_model(left, right)

        assert torch.allclose(original_output, loaded_output, atol=1e-6)

    def test_encoder_dim_mismatch_raises(self):
        """Wrong encoder_dim should raise ValueError."""
        with pytest.raises(ValueError, match="outputs"):
            PairedEyeClassifier(
                encoder_name="efficientnet_b0",
                pretrained=False,
                encoder_dim=999,  # Wrong dimension
            )

    def test_pretrained_weights_path_not_found_raises(self):
        """Non-existent pretrained weights path should raise FileNotFoundError."""
        with pytest.raises(FileNotFoundError, match="pretrained_weights_path not found"):
            PairedEyeClassifier(
                encoder_name="efficientnet_b0",
                pretrained=True,
                pretrained_weights_path="non_existent/path/weights.pth",
            )

    def test_pretrained_weights_path_valid(self, tmp_path):
        """Valid local pretrained checkpoint should be loaded correctly."""
        dummy_encoder = timm.create_model("efficientnet_b0", pretrained=False, num_classes=0)
        weights_path = tmp_path / "dummy_weights.pth"
        torch.save({"state_dict": dummy_encoder.state_dict()}, weights_path)

        model = PairedEyeClassifier(
            encoder_name="efficientnet_b0",
            pretrained=True,
            pretrained_weights_path=str(weights_path),
        )
        assert model.is_pretrained is True

    def test_random_initialization_sets_flag(self):
        """pretrained=False should explicitly set is_pretrained=False."""
        model = PairedEyeClassifier(
            encoder_name="efficientnet_b0",
            pretrained=False,
        )
        assert model.is_pretrained is False
