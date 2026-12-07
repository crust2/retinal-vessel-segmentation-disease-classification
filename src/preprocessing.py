import numpy as np
import cv2
from skimage.morphology import disk, binary_closing, binary_opening


def compute_fov_mask(image: np.ndarray, threshold: int = 20, radius: int = 4) -> np.ndarray:
    """
    image: (H, W, 3) uint8
    Returns: (H, W) bool, True inside the field of view.

    Intensity threshold on the channel sum, then morphological opening to drop
    speckle and closing to fill small holes.
    """
    raw = image.sum(axis=2) > (threshold * 3)
    se = disk(radius)
    return binary_closing(binary_opening(raw, se), se)


def apply_clahe(
    green: np.ndarray,
    clip_limit: float = 2.0,
    tile_grid_size: tuple[int, int] = (8, 8),
) -> np.ndarray:
    """green: (H, W) uint8 -> (H, W) uint8, contrast-enhanced."""
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    return clahe.apply(green)


def normalize_in_fov(image: np.ndarray, fov_mask: np.ndarray) -> np.ndarray:
    """(H, W) float, (H, W) bool -> (H, W) float32, zero-mean/unit-var in FOV."""
    out = np.zeros_like(image, dtype=np.float32)
    if not np.any(fov_mask):
        return out
        
    vals = image[fov_mask]
    mean, std = vals.mean(), vals.std() + 1e-8
    out[fov_mask] = (image[fov_mask] - mean) / std
    return out


def preprocess_fundus_image(
    image: np.ndarray,
    fov_mask: np.ndarray | None = None,
    clahe_clip_limit: float = 2.0,
    clahe_tile_grid_size: tuple[int, int] = (8, 8),
    apply_denoise: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """
    image:    (H, W, 3) uint8 RGB
    fov_mask: optional precomputed (H, W) bool; computed if None

    Returns:
        processed: (H, W) float32 — normalized, CLAHE-enhanced green channel
        fov_mask:  (H, W) bool
    """
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"Expected image with shape (H, W, 3), got {image.shape}")
        
    if fov_mask is None:
        fov_mask = compute_fov_mask(image)
        
    if fov_mask.shape != image.shape[:2]:
        raise ValueError(f"fov_mask shape {fov_mask.shape} does not match image spatial shape {image.shape[:2]}")

    # 1. Green channel (assuming RGB input based on specification)
    green = image[:, :, 1]
    
    # 2. Denoise (optional)
    if apply_denoise:
        green = cv2.medianBlur(green, 3)
        
    # 3. CLAHE
    green_clahe = apply_clahe(green, clip_limit=clahe_clip_limit, tile_grid_size=clahe_tile_grid_size)
    
    # 4. Normalize
    processed = normalize_in_fov(green_clahe.astype(np.float32), fov_mask)
    
    return processed, fov_mask
