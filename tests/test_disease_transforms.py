"""Tests for disease classification transforms and aspect-ratio preserving padding."""

import numpy as np
import pytest
import torch
from PIL import Image

from src.disease.transforms import SquarePad, get_train_transforms, get_val_transforms


class TestTransforms:
    """Test SquarePad and composed transforms for retinal images."""

    def test_square_pad_wide_image(self):
        """Wide image (W > H) should be padded on top and bottom to a square."""
        img = Image.new("RGB", (300, 200), color=(100, 150, 200))
        padder = SquarePad()
        padded = padder(img)

        assert padded.size == (300, 300)
        # Check that center contains original image and borders are zero (black)
        arr = np.array(padded)
        # Top border should be black (0, 0, 0)
        assert (arr[0:40, :, :] == 0).all()
        # Bottom border should be black (0, 0, 0)
        assert (arr[260:300, :, :] == 0).all()
        # Center should retain image color
        assert (arr[100:150, 50:250, :] == [100, 150, 200]).all()

    def test_square_pad_tall_image(self):
        """Tall image (H > W) should be padded on left and right to a square."""
        img = Image.new("RGB", (200, 300), color=(100, 150, 200))
        padder = SquarePad()
        padded = padder(img)

        assert padded.size == (300, 300)
        arr = np.array(padded)
        # Left border should be black
        assert (arr[:, 0:40, :] == 0).all()
        # Right border should be black
        assert (arr[:, 260:300, :] == 0).all()

    def test_square_pad_already_square(self):
        """Square image (W == H) should remain unchanged in dimension."""
        img = Image.new("RGB", (256, 256), color=(50, 50, 50))
        padder = SquarePad()
        padded = padder(img)
        assert padded.size == (256, 256)

    def test_val_transforms_output_shape(self):
        """Validation transforms on non-square image should produce [3, 224, 224] tensor."""
        img = Image.new("RGB", (3456, 2304), color=(80, 120, 160))
        val_tf = get_val_transforms(224)
        tensor = val_tf(img)

        assert isinstance(tensor, torch.Tensor)
        assert tensor.shape == (3, 224, 224)
        assert not torch.isnan(tensor).any()

    def test_train_transforms_output_shape(self):
        """Training transforms on non-square image should produce [3, 224, 224] tensor."""
        img = Image.new("RGB", (3456, 2304), color=(80, 120, 160))
        train_tf = get_train_transforms(224)
        tensor = train_tf(img)

        assert isinstance(tensor, torch.Tensor)
        assert tensor.shape == (3, 224, 224)
        assert not torch.isnan(tensor).any()
