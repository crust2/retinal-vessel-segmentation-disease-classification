import pytest
import torch
from src.models.transformer import GraphTransformerEncoder

def test_transformer_shape_and_finite():
    N, d_g = 10, 64
    h_gnn = torch.randn(N, d_g)
    pos = torch.rand(N, 2)
    
    model = GraphTransformerEncoder(gnn_dim=d_g, d_model=32, nhead=2, num_layers=1)
    out = model(h_gnn, pos)
    
    assert out.shape == (N, 32)
    assert not torch.isnan(out).any()

def test_transformer_exceeds_budget():
    N, d_g = 12001, 64
    h_gnn = torch.randn(N, d_g)
    pos = torch.rand(N, 2)
    
    model = GraphTransformerEncoder(gnn_dim=d_g, d_model=32, nhead=2, num_layers=1)
    with pytest.raises(ValueError, match="exceeds the full-attention budget"):
        model(h_gnn, pos)
