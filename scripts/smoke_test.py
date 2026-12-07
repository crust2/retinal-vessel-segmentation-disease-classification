import numpy as np
import torch
import cv2

# 1. Imports from our project
from src.preprocessing import preprocess_fundus_image
from src.graph_construction import generate_superpixels, extract_node_features, build_candidate_edges, build_graph
from src.utils import derive_node_labels
from src.models.hybrid_model import HybridVesselSegmentationModel
from src.losses import node_loss
from src.reconstruction import reconstruct_mask, binarize
from src.metrics import pixel_metrics

def main():
    print("Running complete synthetic end-to-end smoke test...")

    # Generate synthetic retinal-like image (H, W, 3)
    H, W = 128, 128
    image = np.random.randint(0, 256, (H, W, 3), dtype=np.uint8)
    
    # Generate FOV mask (circular)
    Y, X = np.ogrid[:H, :W]
    center_y, center_x = H // 2, W // 2
    radius = min(H, W) // 2 - 4
    fov_mask = ((Y - center_y)**2 + (X - center_x)**2 <= radius**2)
    
    # Generate ground truth vessel mask
    gt_mask = np.random.rand(H, W) > 0.9
    gt_mask = gt_mask & fov_mask

    # 1. preprocessing
    processed, fov = preprocess_fundus_image(image, fov_mask)
    assert processed.shape == (H, W)
    assert not np.isnan(processed).any()

    # 2. SLIC superpixel generation & 3. contiguous node relabeling
    label_map, n_nodes = generate_superpixels(processed, fov_mask, n_segments=100)
    assert label_map.shape == (H, W)
    assert label_map.max() == n_nodes - 1
    assert (label_map[~fov_mask] == -1).all()

    # Handle isolated/zero-pixel nodes for robustness check
    if n_nodes > 0:
        # Check invalid/out-of-FOV
        assert np.all(label_map[~fov_mask] == -1)
    
    # 4. node feature extraction
    x_feat, pos = extract_node_features(processed, label_map, n_nodes, fov_mask, use_frangi=True)
    assert x_feat.shape == (n_nodes, 19)
    assert pos.shape == (n_nodes, 2)
    assert not np.isnan(x_feat).any()
    assert not np.isnan(pos).any()
    assert np.isfinite(x_feat).all()
    assert np.isfinite(pos).all()

    # 5. graph construction
    edge_index = build_candidate_edges(label_map, n_nodes)
    assert edge_index.shape[0] == 2
    
    data = build_graph(x_feat, edge_index, pos, label_map, fov_mask)
    
    # 6. derive node labels
    y_node = derive_node_labels(label_map, gt_mask, n_nodes)
    assert y_node.shape == (n_nodes,)
    
    # 7 & 8. Model forward pass (GATv2 + Transformer + Node Classifier)
    model = HybridVesselSegmentationModel(node_feat_dim=19)
    # Check execution on CPU
    assert next(model.parameters()).device == torch.device('cpu')
    
    logits = model(data.x, data.edge_index, data.pos)
    assert logits.shape == (n_nodes,)
    assert not torch.isnan(logits).any()
    assert torch.isfinite(logits).all()

    # 11. loss calculation
    loss = node_loss(logits, torch.from_numpy(y_node).float())
    assert not torch.isnan(loss)
    assert torch.isfinite(loss)
    
    loss.backward()

    # 10. pixel-level reconstruction
    node_probs = torch.sigmoid(logits).detach().numpy()
    reconstructed = reconstruct_mask(node_probs, label_map)
    assert reconstructed.shape == (H, W)
    
    binarized = binarize(reconstructed, threshold=0.5)
    
    # 12. Dice and other metrics
    metrics = pixel_metrics(binarized, gt_mask, fov_mask, prob_mask=reconstructed)
    assert "dice" in metrics
    assert "auc" in metrics

    print("All checks passed successfully!")

if __name__ == "__main__":
    main()
