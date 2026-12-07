import numpy as np
import torch
from torch_geometric.data import Data
from skimage.segmentation import slic
from skimage.feature import local_binary_pattern
from skimage.filters import frangi

LBP_P = 8
LBP_R = 1
N_LBP_BINS = LBP_P + 2      


def generate_superpixels(
    processed_image: np.ndarray,
    fov_mask: np.ndarray,
    n_segments: int = 4000,
    compactness: float = 0.05,
) -> tuple[np.ndarray, int]:
    """
    processed_image: (H, W) float32 from preprocess_fundus_image
    fov_mask:        (H, W) bool
    n_segments:      target superpixel count, resolution-dependent
    compactness:     lower -> superpixels follow image gradients more closely

    Returns:
        label_map: (H, W) int32. Node ids are CONTIGUOUS 0..N-1 inside the FOV;
                   out-of-FOV pixels are -1.
        n_nodes:   N
    """
    raw = slic(
        processed_image.astype(np.float64),
        n_segments=n_segments,
        compactness=compactness,
        mask=fov_mask,
        channel_axis=None,
        start_label=1,
        enforce_connectivity=True,
    )
    
    present = np.unique(raw[raw > 0])
    lookup = np.full(raw.max() + 1, -1, dtype=np.int32)
    lookup[present] = np.arange(present.size, dtype=np.int32)

    label_map = lookup[raw]
    label_map[~fov_mask] = -1
    return label_map, int(present.size)


def extract_node_features(
    processed_image: np.ndarray,
    label_map: np.ndarray,
    n_nodes: int,
    fov_mask: np.ndarray,
    use_frangi: bool = True,
    frangi_sigmas: list[float] | tuple[float, ...] = (1, 2, 3),
) -> tuple[np.ndarray, np.ndarray]:
    """
    processed_image: (H, W) float32
    label_map:       (H, W) int32 in {-1, 0..N-1}
    n_nodes:         N
    fov_mask:        (H, W) bool
    use_frangi:      append 2 vesselness columns

    Returns:
        x:   (N, F) float32 node features, per-column z-scored across nodes
        pos: (N, 2) float32 normalized centroids in [0, 1], NOT z-scored
    """
    if n_nodes == 0:
        f_dim = 7 + N_LBP_BINS + (2 if use_frangi else 0)
        return np.zeros((0, f_dim), dtype=np.float32), np.zeros((0, 2), dtype=np.float32)

    H, W = processed_image.shape
    valid = label_map >= 0
    labels = label_map[valid]
    pixels = processed_image[valid]
    
    counts = np.bincount(labels, minlength=n_nodes)
    valid_nodes = counts > 0
    
    # 0, 1: Mean intensity, intensity std
    mean_intensity = np.bincount(labels, weights=pixels, minlength=n_nodes) / np.maximum(counts, 1)
    
    # Variance trick: E[X^2] - E[X]^2
    sq_mean = np.bincount(labels, weights=pixels**2, minlength=n_nodes) / np.maximum(counts, 1)
    intensity_var = np.maximum(sq_mean - mean_intensity**2, 0)
    intensity_std = np.sqrt(intensity_var)
    
    # 2: Local contrast (max - min)
    # Using np.bincount equivalent for min/max is tricky, so we use a vectorized approach with np.maximum.at
    node_min = np.full(n_nodes, np.inf, dtype=np.float32)
    node_max = np.full(n_nodes, -np.inf, dtype=np.float32)
    np.minimum.at(node_min, labels, pixels)
    np.maximum.at(node_max, labels, pixels)
    node_min[~valid_nodes] = 0
    node_max[~valid_nodes] = 0
    local_contrast = node_max - node_min
    
    # 3: Mean Sobel gradient
    import cv2
    grad_x = cv2.Sobel(processed_image, cv2.CV_32F, 1, 0, ksize=3)
    grad_y = cv2.Sobel(processed_image, cv2.CV_32F, 0, 1, ksize=3)
    grad_mag = np.sqrt(grad_x**2 + grad_y**2)
    gradient_mean = np.bincount(labels, weights=grad_mag[valid], minlength=n_nodes) / np.maximum(counts, 1)
    
    # 4: Region area (normalized by FOV)
    total_fov_area = max(fov_mask.sum(), 1)
    region_area = counts / total_fov_area
    
    # 5, 6: Centroids
    y_coords, x_coords = np.nonzero(valid)
    y_sum = np.bincount(labels, weights=y_coords, minlength=n_nodes)
    x_sum = np.bincount(labels, weights=x_coords, minlength=n_nodes)
    
    c_y = y_sum / np.maximum(counts, 1)
    c_x = x_sum / np.maximum(counts, 1)
    
    pos_y = c_y / max(H - 1, 1)
    pos_x = c_x / max(W - 1, 1)
    pos = np.stack([pos_x, pos_y], axis=-1).astype(np.float32)
    
    # 7..7+N_LBP_BINS-1: LBP histogram
    lbp_map = local_binary_pattern(processed_image, P=LBP_P, R=LBP_R, method="uniform")
    lbp_vals = lbp_map[valid].astype(np.int32)
    
    # For bincounting 2D arrays, we can offset labels
    flat_indices = labels * N_LBP_BINS + lbp_vals
    hist_flat = np.bincount(flat_indices, minlength=n_nodes * N_LBP_BINS)
    lbp_hist = hist_flat.reshape(n_nodes, N_LBP_BINS).astype(np.float32)
    lbp_hist = lbp_hist / np.maximum(lbp_hist.sum(axis=1, keepdims=True), 1e-8)
    
    features = [
        mean_intensity,
        intensity_std,
        local_contrast,
        gradient_mean,
        region_area,
        pos_x.copy(),
        pos_y.copy(),
        lbp_hist,
    ]
    
    # Optional Frangi
    if use_frangi:
        frangi_map = frangi(processed_image, sigmas=frangi_sigmas, black_ridges=False)
        f_mean = np.bincount(labels, weights=frangi_map[valid], minlength=n_nodes) / np.maximum(counts, 1)
        f_max = np.full(n_nodes, 0.0, dtype=np.float32)
        np.maximum.at(f_max, labels, frangi_map[valid].astype(np.float32))
        f_max[~valid_nodes] = 0.0
        features.extend([f_mean, f_max])
        
    x = np.column_stack(features).astype(np.float32)
    
    # Z-score features
    for col in range(x.shape[1]):
        col_vals = x[:, col]
        col_mean = col_vals.mean()
        col_std = col_vals.std() + 1e-8
        x[:, col] = (col_vals - col_mean) / col_std
        
    return x, pos


def build_candidate_edges(label_map: np.ndarray, n_nodes: int) -> np.ndarray:
    """
    label_map: (H, W) int32 in {-1, 0..N-1}
    Returns: edge_index (2, E) int64 in PyG COO format, symmetric.
    """
    a_h, b_h = label_map[:, :-1], label_map[:, 1:]
    m_h = (a_h >= 0) & (b_h >= 0) & (a_h != b_h)
    
    a_v, b_v = label_map[:-1, :], label_map[1:, :]
    m_v = (a_v >= 0) & (b_v >= 0) & (a_v != b_v)
    
    u = np.concatenate([a_h[m_h], a_v[m_v]])
    v = np.concatenate([b_h[m_h], b_v[m_v]])
    
    if len(u) == 0:
        return np.zeros((2, 0), dtype=np.int64)
        
    edges_fwd = (u.astype(np.int64) << 32) | v.astype(np.int64)
    edges_bwd = (v.astype(np.int64) << 32) | u.astype(np.int64)
    unique_edges = np.unique(np.concatenate([edges_fwd, edges_bwd]))
    
    u_res = (unique_edges >> 32).astype(np.int64)
    v_res = (unique_edges & 0xFFFFFFFF).astype(np.int64)
    return np.stack([u_res, v_res], axis=0)


def build_graph(
    x: np.ndarray,
    edge_index: np.ndarray,
    pos: np.ndarray,
    label_map: np.ndarray,
    fov_mask: np.ndarray,
) -> Data:
    """
    x:          (N, F)      from extract_node_features
    edge_index: (2, E)      from build_candidate_edges
    pos:        (N, 2)      raw normalized centroids in [0, 1]
    label_map:  (H, W)      carried through for mask reconstruction
    fov_mask:   (H, W)      carried through for FOV-restricted metrics
    """
    data = Data(
        x=torch.from_numpy(x).float(),
        edge_index=torch.from_numpy(edge_index).long(),
        pos=torch.from_numpy(pos).float(),
    )
    data.label_map = label_map
    data.fov_mask = fov_mask
    return data
