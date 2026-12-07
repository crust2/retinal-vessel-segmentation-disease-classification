import pytest
import torch
from src.models.hybrid_model import HybridVesselSegmentationModel
from src.losses import node_loss

def test_end_to_end_smoke():
    N, F = 100, 19
    E = 150
    x = torch.randn(N, F)
    edge_index = torch.randint(0, N, (2, E))
    pos = torch.rand(N, 2)
    y_node = (torch.rand(N) > 0.8).float()
    
    model = HybridVesselSegmentationModel(node_feat_dim=F)
    
    # Forward pass
    logits = model(x, edge_index, pos)
    assert logits.shape == (N,)
    assert not torch.isnan(logits).any()
    
    # Loss computation
    loss = node_loss(logits, y_node)
    assert not torch.isnan(loss)
    
    # Backward pass
    loss.backward()
    for name, param in model.named_parameters():
        assert param.grad is not None, f"Missing grad in {name}"
        assert not torch.isnan(param.grad).any()
