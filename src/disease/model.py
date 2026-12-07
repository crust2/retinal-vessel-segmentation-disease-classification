"""Paired-eye disease classification model for ODIR-5K.

Architecture:
    - Shared EfficientNet-B0 encoder for left and right eye images
    - Feature concatenation fusion
    - Multi-label classification head (8 categories)
    - BCEWithLogitsLoss for multi-label training
"""

from pathlib import Path
import torch
import torch.nn as nn
import timm


class PairedEyeClassifier(nn.Module):
    """Classifies ocular diseases from paired left/right fundus images.

    Uses a shared pretrained encoder for both eyes, concatenates the
    feature embeddings, and produces 8 multi-label logits via a
    classification head.

    Args:
        encoder_name: timm model name for the image encoder.
        pretrained: Whether to use ImageNet-pretrained weights.
        encoder_dim: Output feature dimension of the encoder.
        fusion_dim: Hidden dimension of the fusion/classification head.
        num_classes: Number of output categories (default: 8 for ODIR-5K).
        dropout: Dropout rate in the classification head.
    """

    def __init__(
        self,
        encoder_name: str = "efficientnet_b0",
        pretrained: bool = True,
        encoder_dim: int = 1280,
        fusion_dim: int = 512,
        num_classes: int = 8,
        dropout: float = 0.3,
        pretrained_weights_path: str = None,
    ):
        super().__init__()
        self.encoder_name = encoder_name
        self.num_classes = num_classes
        self.is_pretrained = False

        # 1. Check for explicit local pretrained weights path
        if pretrained_weights_path:
            weights_file = Path(pretrained_weights_path)
            if not weights_file.exists():
                raise FileNotFoundError(
                    f"Specified pretrained_weights_path not found: {pretrained_weights_path}"
                )
            self.encoder = timm.create_model(
                encoder_name, pretrained=False, num_classes=0
            )
            state_dict = torch.load(weights_file, map_location="cpu")
            if "state_dict" in state_dict:
                state_dict = state_dict["state_dict"]
            elif "model" in state_dict:
                state_dict = state_dict["model"]
            self.encoder.load_state_dict(state_dict, strict=False)
            self.is_pretrained = True
        elif pretrained:
            # Check known local cache paths before attempting network download
            local_candidates = [
                Path("checkpoints/disease/efficientnet_b0_pretrained.pth"),
                Path.home() / ".cache/torch/hub/checkpoints/efficientnet_b0_rwightman-7f5810bc.pth",
            ]
            loaded_local = False
            for cand in local_candidates:
                if cand.exists() and cand.stat().st_size > 10_000_000:
                    try:
                        self.encoder = timm.create_model(
                            encoder_name, pretrained=False, num_classes=0
                        )
                        state_dict = torch.load(cand, map_location="cpu")
                        if "state_dict" in state_dict:
                            state_dict = state_dict["state_dict"]
                        self.encoder.load_state_dict(state_dict, strict=False)
                        self.is_pretrained = True
                        loaded_local = True
                        break
                    except Exception:
                        pass

            if not loaded_local:
                try:
                    self.encoder = timm.create_model(
                        encoder_name, pretrained=True, num_classes=0
                    )
                    self.is_pretrained = True
                except Exception as e:
                    raise RuntimeError(
                        f"Failed to load ImageNet-pretrained weights for '{encoder_name}': {e}.\n"
                        f"Action required:\n"
                        f"1. Download EfficientNet-B0 weights offline and place at "
                        f"'checkpoints/disease/efficientnet_b0_pretrained.pth', or\n"
                        f"2. Specify 'model.pretrained_weights_path' in your config, or\n"
                        f"3. Set 'model.pretrained: false' if you explicitly intend to train from random initialization."
                    ) from e
        else:
            # Explicit random initialization
            self.encoder = timm.create_model(
                encoder_name, pretrained=False, num_classes=0
            )
            self.is_pretrained = False

        # Verify encoder output dimension
        with torch.no_grad():
            dummy = torch.randn(1, 3, 224, 224)
            actual_dim = self.encoder(dummy).shape[1]
        if actual_dim != encoder_dim:
            raise ValueError(
                f"Encoder '{encoder_name}' outputs {actual_dim}-dim features, "
                f"but encoder_dim={encoder_dim} was specified."
            )

        # Classification head: fuses left+right features
        self.classifier = nn.Sequential(
            nn.Linear(encoder_dim * 2, fusion_dim),
            nn.BatchNorm1d(fusion_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(fusion_dim, fusion_dim // 2),
            nn.BatchNorm1d(fusion_dim // 2),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout * 0.5),
            nn.Linear(fusion_dim // 2, num_classes),
        )

    def forward(
        self, left_images: torch.Tensor, right_images: torch.Tensor
    ) -> torch.Tensor:
        """Forward pass producing raw logits (before sigmoid).

        Args:
            left_images: Batch of left-eye fundus images [B, 3, H, W].
            right_images: Batch of right-eye fundus images [B, 3, H, W].

        Returns:
            Logits tensor of shape [B, num_classes].
        """
        left_features = self.encoder(left_images)
        right_features = self.encoder(right_images)
        fused = torch.cat([left_features, right_features], dim=1)
        return self.classifier(fused)

    def predict_proba(
        self, left_images: torch.Tensor, right_images: torch.Tensor
    ) -> torch.Tensor:
        """Predict class probabilities (sigmoid outputs).

        Args:
            left_images: Batch of left-eye fundus images [B, 3, H, W].
            right_images: Batch of right-eye fundus images [B, 3, H, W].

        Returns:
            Probability tensor of shape [B, num_classes], values in [0, 1].
        """
        logits = self.forward(left_images, right_images)
        return torch.sigmoid(logits)
