import pytest
import torch
from src.models.gnn import GraphAttentionEncoder

def test_gnn_shape_and_finite():
    N, F = 10, 19
    E = 14
    x = torch.randn(N, F)
    edge_index = torch.randint(0, N, (2, E))
    
    model = GraphAttentionEncoder(in_channels=F, hidden_channels=16, out_channels=32, heads=2, num_layers=2)
    out = model(x, edge_index)
    
    assert out.shape == (N, 32)
    assert not torch.isnan(out).any()
    assert not torch.isinf(out).any()

def test_gnn_backward():
    N, F = 5, 19
    E = 6
    x = torch.randn(N, F, requires_grad=True)
    edge_index = torch.randint(0, N, (2, E))
    
    model = GraphAttentionEncoder(in_channels=F, hidden_channels=16, out_channels=32, heads=2, num_layers=2)
    out = model(x, edge_index)
    
    loss = out.sum()
    loss.backward()
    
    for name, param in model.named_parameters():
        assert param.grad is not None, f"No gradient for {name}"
        assert not torch.isnan(param.grad).any()
