"""
Patch extraction and assembly pipeline for high-resolution retinal fundus images.
Enables computationally practical superpixel graph construction on FIVES (2048x2048)
and HRF (3504x2336) while strictly preserving image-mask alignment and thin vessels.
"""
from typing import List, Dict, Tuple, Optional, Generator
import numpy as np
import torch
from PIL import Image

from .preprocessing import preprocess_fundus_image
from .graph_construction import generate_superpixels, extract_node_features, build_candidate_edges
from .utils import derive_node_labels


def extract_patches(
    image: np.ndarray,
    mask: Optional[np.ndarray] = None,
    fov_mask: Optional[np.ndarray] = None,
    patch_size: int = 512,
    stride: Optional[int] = None,
    min_fov_coverage: float = 0.25,
) -> List[Dict]:
    """
    Extract regular spatial patches from an image, mask, and FOV mask synchronously.
    
    Args:
        image: (H, W, 3) uint8 or (H, W) float preprocessed image
        mask: Optional (H, W) bool/uint8 vessel mask
        fov_mask: Optional (H, W) bool FOV mask
        patch_size: Square patch side length (e.g. 512 or 1024)
        stride: Step size between patches. If None, defaults to patch_size (non-overlapping)
        min_fov_coverage: Minimum fraction of FOV mask required inside patch to be kept
        
    Returns:
        List of patch dictionaries containing sliced arrays and bounding box coordinates.
    """
    H, W = image.shape[:2]
    if stride is None:
        stride = patch_size
        
    if fov_mask is None:
        fov_mask = np.ones((H, W), dtype=bool)
        
    patches = []
    
    y_steps = list(range(0, H - patch_size + 1, stride))
    if not y_steps or y_steps[-1] + patch_size < H:
        y_steps.append(H - patch_size)
        
    x_steps = list(range(0, W - patch_size + 1, stride))
    if not x_steps or x_steps[-1] + patch_size < W:
        x_steps.append(W - patch_size)
        
    # Remove duplicate coordinates if image dimensions match grid exactly
    y_steps = sorted(list(set(y_steps)))
    x_steps = sorted(list(set(x_steps)))
    
    for y0 in y_steps:
        for x0 in x_steps:
            y1, x1 = y0 + patch_size, x0 + patch_size
            
            p_fov = fov_mask[y0:y1, x0:x1]
            # Discard patches that are predominantly out-of-FOV black borders
            if p_fov.mean() < min_fov_coverage:
                continue
                
            p_img = image[y0:y1, x0:x1]
            p_mask = mask[y0:y1, x0:x1] if mask is not None else None
            
            patches.append({
                "patch_image": p_img,
                "patch_mask": p_mask,
                "patch_fov": p_fov,
                "bbox": (y0, x0, y1, x1),
                "parent_shape": (H, W),
            })
            
    return patches


def assemble_patches(
    patch_predictions: List[np.ndarray],
    bboxes: List[Tuple[int, int, int, int]],
    parent_shape: Tuple[int, int],
) -> np.ndarray:
    """
    Assemble reconstructed patch probability maps back into a full-resolution probability map.
    
    Args:
        patch_predictions: List of (patch_h, patch_w) float32 probability maps
        bboxes: List of (y0, x0, y1, x1) bounding boxes matching each patch
        parent_shape: (H, W) full image resolution
        
    Returns:
        (H, W) float32 probability map with overlap averaging.
    """
    H, W = parent_shape
    accum_prob = np.zeros((H, W), dtype=np.float32)
    accum_count = np.zeros((H, W), dtype=np.float32)
    
    for pred, (y0, x0, y1, x1) in zip(patch_predictions, bboxes):
        accum_prob[y0:y1, x0:x1] += pred
        accum_count[y0:y1, x0:x1] += 1.0
        
    # Avoid division by zero in unvisited border regions
    valid = accum_count > 0
    full_prob = np.zeros((H, W), dtype=np.float32)
    full_prob[valid] = accum_prob[valid] / accum_count[valid]
    return full_prob


def build_patch_graph_data(
    patch_proc: np.ndarray,
    patch_fov: np.ndarray,
    patch_mask: Optional[np.ndarray],
    graph_config: Dict,
    bbox: Tuple[int, int, int, int],
    parent_shape: Tuple[int, int],
    image_path: str,
) -> Dict:
    """
    Build PyG Data dictionary for a single patch.
    """
    n_segments = graph_config.get("n_segments", 2000)
    compactness = graph_config.get("compactness", 8.0)
    frangi_sigmas = tuple(graph_config.get("frangi_sigmas", (1, 2, 3)))
    use_frangi = graph_config.get("use_frangi", True)
    vessel_thresh = graph_config.get("vessel_fraction_threshold", 0.5)
    
    # 1. Superpixels
    label_map, n_nodes = generate_superpixels(
        patch_proc, patch_fov,
        n_segments=n_segments,
        compactness=compactness
    )
    
    # 2. Node features
    x, pos = extract_node_features(
        patch_proc, label_map, n_nodes, patch_fov,
        use_frangi=use_frangi,
        frangi_sigmas=frangi_sigmas
    )
    
    # 3. Candidate edges
    edge_index = build_candidate_edges(label_map, n_nodes)
    
    # 4. Ground-truth node labels if mask available
    if patch_mask is not None:
        y_node = derive_node_labels(label_map, patch_mask.astype(bool), n_nodes, threshold=vessel_thresh)
        has_gt = True
    else:
        y_node = np.zeros(n_nodes, dtype=np.float32)
        has_gt = False
        
    return {
        "x": torch.from_numpy(x).float(),
        "edge_index": torch.from_numpy(edge_index).long(),
        "pos": torch.from_numpy(pos).float(),
        "y_node": torch.from_numpy(y_node).float(),
        "label_map": label_map,
        "fov_mask": patch_fov,
        "gt_mask": patch_mask,
        "has_gt": has_gt,
        "n_nodes": n_nodes,
        "bbox": bbox,
        "parent_shape": parent_shape,
        "image_path": image_path,
    }
