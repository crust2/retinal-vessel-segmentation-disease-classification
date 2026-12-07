import numpy as np


def reconstruct_mask(node_probs: np.ndarray, label_map: np.ndarray) -> np.ndarray:
    """
    node_probs: (N,) vessel probability per node
    label_map:  (H, W) int32 in {-1, 0..N-1}

    Returns: (H, W) float32 probability mask. Out-of-FOV pixels are 0.
    """
    out = np.zeros(label_map.shape, dtype=np.float32)
    valid = label_map >= 0
    out[valid] = node_probs[label_map[valid]]
    return out


def binarize(prob_mask: np.ndarray, threshold: float = 0.5) -> np.ndarray:
    """(H, W) float -> (H, W) uint8"""
    return (prob_mask > threshold).astype(np.uint8)
