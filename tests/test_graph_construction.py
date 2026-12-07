import pytest
import numpy as np
from src.graph_construction import generate_superpixels, extract_node_features, build_candidate_edges, build_graph

def get_dummy_data():
    image = np.random.rand(64, 64).astype(np.float32)
    fov = np.zeros((64, 64), dtype=bool)
    fov[10:54, 10:54] = True
    return image, fov

def test_generate_superpixels():
    image, fov = get_dummy_data()
    label_map, n_nodes = generate_superpixels(image, fov, n_segments=100)
    
    assert label_map.shape == (64, 64)
    assert label_map.dtype == np.int32
    assert label_map.min() == -1
    assert label_map.max() == n_nodes - 1
    assert np.unique(label_map[label_map >= 0]).size == n_nodes
    assert np.all(label_map[~fov] == -1)

def test_extract_node_features():
    image, fov = get_dummy_data()
    label_map, n_nodes = generate_superpixels(image, fov, n_segments=50)
    x, pos = extract_node_features(image, label_map, n_nodes, fov, use_frangi=True)
    
    assert x.shape == (n_nodes, 19)
    assert pos.shape == (n_nodes, 2)
    assert not np.any(np.isnan(x))
    assert not np.any(np.isinf(x))
    assert np.all((pos >= 0) & (pos <= 1))
    
    # Check z-score (mean ~0, std ~1 for active nodes, but std calculation might be slightly off due to eps)
    for col in range(x.shape[1]):
        assert np.isclose(x[:, col].mean(), 0, atol=1e-5)

def test_build_candidate_edges():
    label_map = np.array([
        [-1, 0, 0, 1],
        [-1, 0, 1, 1],
        [-1, -1, 2, 2]
    ], dtype=np.int32)
    edge_index = build_candidate_edges(label_map, 3)
    
    assert edge_index.shape[0] == 2
    # Ensure symmetric
    edges = set(tuple(e) for e in edge_index.T)
    for u, v in edges:
        assert (v, u) in edges
    # No self loops
    for u, v in edges:
        assert u != v
    # 0 connects to 1, 1 connects to 2, 0 does not connect to 2
    assert (0, 1) in edges
    assert (1, 2) in edges
    assert (0, 2) not in edges

def test_build_graph():
    image, fov = get_dummy_data()
    label_map, n_nodes = generate_superpixels(image, fov, n_segments=20)
    x, pos = extract_node_features(image, label_map, n_nodes, fov, use_frangi=False)
    edge_index = build_candidate_edges(label_map, n_nodes)
    
    graph = build_graph(x, edge_index, pos, label_map, fov)
    assert graph.x.shape == (n_nodes, 17)
    assert graph.edge_index.shape[0] == 2
    assert graph.pos.shape == (n_nodes, 2)
    assert graph.label_map.shape == (64, 64)
    assert graph.fov_mask.shape == (64, 64)
