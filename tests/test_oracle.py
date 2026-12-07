import pytest
import numpy as np
from src.utils import derive_node_labels
from src.reconstruction import reconstruct_mask, binarize
from src.oracle import oracle_ceiling

def test_derive_node_labels():
    label_map = np.array([
        [-1, 0, 0],
        [-1, 0, 1],
        [-1, 1, 1]
    ], dtype=np.int32)
    pixel_gt = np.array([
        [0, 1, 1], # node 0: 2 vessel pixels, 1 background
        [0, 0, 0], # node 1: 0 vessel pixels
        [0, 0, 1]  # node 1: 1 vessel pixel, 2 background
    ], dtype=bool)
    # node 0 size = 3, vessel = 2 -> fraction = 0.66
    # node 1 size = 3, vessel = 1 -> fraction = 0.33
    y_node = derive_node_labels(label_map, pixel_gt, 2, threshold=0.5)
    
    assert y_node.shape == (2,)
    assert y_node[0] == 1.0
    assert y_node[1] == 0.0

def test_reconstruct_mask():
    label_map = np.array([
        [-1, 0, 0],
        [-1, 0, 1],
        [-1, 1, 1]
    ], dtype=np.int32)
    node_probs = np.array([0.9, 0.1], dtype=np.float32)
    mask = reconstruct_mask(node_probs, label_map)
    
    assert mask.shape == (3, 3)
    assert mask[0, 0] == 0.0
    assert mask[0, 1] == 0.9
    assert mask[2, 2] == 0.1

def test_oracle_ceiling():
    label_map = np.array([
        [-1, 0, 0],
        [-1, 0, 1],
        [-1, 1, 1]
    ], dtype=np.int32)
    pixel_gt = np.array([
        [0, 1, 1], 
        [0, 0, 0], 
        [0, 0, 1]  
    ], dtype=bool)
    fov_mask = label_map >= 0
    metrics = oracle_ceiling(label_map, pixel_gt, fov_mask, 2, threshold=0.5)
    
    assert "dice" in metrics
    assert "sensitivity" in metrics
    assert "specificity" in metrics
    assert "accuracy" in metrics
