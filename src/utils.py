import numpy as np

def derive_node_labels(
    label_map: np.ndarray,
    pixel_gt: np.ndarray,
    num_nodes: int,
    threshold: float = 0.5,
) -> np.ndarray:
    """
    label_map:     (H, W) int32 in {-1, 0..N-1}
    pixel_gt:      (H, W) bool, True = vessel pixel
    num_nodes:     N
    threshold:     a superpixel is vessel if >= this fraction of pixels are vessel pixels

    Returns: y_node (N,) float32 in {0.0, 1.0}, node order matching
             extract_node_features / build_graph.
    """
    valid = label_map >= 0
    labels = label_map[valid].ravel()
    gt = pixel_gt[valid].ravel().astype(np.float32)

    counts = np.bincount(labels, minlength=num_nodes).astype(np.float32)
    vessel = np.bincount(labels, weights=gt, minlength=num_nodes)

    fraction = np.divide(vessel, counts, out=np.zeros_like(vessel), where=counts > 0)
    return (fraction >= threshold).astype(np.float32)
