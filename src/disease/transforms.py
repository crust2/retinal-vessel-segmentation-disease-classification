"""Image transforms for ODIR-5K disease classification training and inference."""

from torchvision import transforms


class SquarePad:
    """Pad rectangular image to a square with black borders to preserve aspect ratio."""

    def __call__(self, image):
        w, h = image.size
        max_dim = max(w, h)
        pad_left = (max_dim - w) // 2
        pad_top = (max_dim - h) // 2
        pad_right = max_dim - w - pad_left
        pad_bottom = max_dim - h - pad_top
        return transforms.functional.pad(
            image, (pad_left, pad_top, pad_right, pad_bottom), fill=0, padding_mode="constant"
        )


def get_train_transforms(image_size: int = 224) -> transforms.Compose:
    """Training transforms with aspect-ratio preserving padding and data augmentation.

    Args:
        image_size: Target image size (square).

    Returns:
        Composed transform pipeline.
    """
    return transforms.Compose([
        SquarePad(),
        transforms.Resize((image_size, image_size)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.5),
        transforms.RandomRotation(degrees=15),
        transforms.ColorJitter(
            brightness=0.2, contrast=0.2, saturation=0.1, hue=0.05
        ),
        transforms.RandomAffine(degrees=0, translate=(0.05, 0.05)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])


def get_val_transforms(image_size: int = 224) -> transforms.Compose:
    """Validation/inference transforms with aspect-ratio preserving padding (no augmentation).

    Args:
        image_size: Target image size (square).

    Returns:
        Composed transform pipeline.
    """
    return transforms.Compose([
        SquarePad(),
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])


def get_inverse_normalize() -> transforms.Normalize:
    """Inverse of ImageNet normalization for visualization."""
    return transforms.Normalize(
        mean=[-0.485 / 0.229, -0.456 / 0.224, -0.406 / 0.225],
        std=[1 / 0.229, 1 / 0.224, 1 / 0.225],
    )
