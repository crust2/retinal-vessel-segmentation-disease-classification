import numpy as np
from .utils import derive_node_labels
from .reconstruction import reconstruct_mask, binarize
from .metrics import pixel_metrics

def oracle_ceiling(
    label_map: np.ndarray,
    pixel_gt_mask: np.ndarray,
    fov_mask: np.ndarray,
    n_nodes: int,
    threshold: float = 0.5
) -> dict:
    """
    Reconstruct a mask from PERFECT node labels and score it against the
    pixel-level ground truth. This is the best result the architecture can
    achieve on this image with this superpixel grid.

    Returns a dict of pixel-level metrics.
    """
    y_node = derive_node_labels(label_map, pixel_gt_mask, n_nodes, threshold)
    oracle_mask = binarize(reconstruct_mask(y_node, label_map))
    return pixel_metrics(oracle_mask, pixel_gt_mask, fov_mask)
