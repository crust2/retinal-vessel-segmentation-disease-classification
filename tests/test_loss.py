import pytest
import torch
# pyrefly: ignore [missing-import]
from src.losses import node_loss

def test_node_loss_numerical_stability():
    # Extremely large positive and negative logits
    logits = torch.tensor([100.0, -100.0, 50.0, -50.0], requires_grad=True)
    y_node = torch.tensor([1.0, 0.0, 0.0, 1.0])
    
    loss = node_loss(logits, y_node, lambda_bce=0.5, lambda_dice=0.5)
    assert not torch.isnan(loss)
    assert not torch.isinf(loss)
    
    loss.backward()
    assert not torch.isnan(logits.grad).any()

def test_node_loss_zero_positive_nodes():
    logits = torch.randn(5, requires_grad=True)
    y_node = torch.zeros(5)
    
    loss = node_loss(logits, y_node)
    assert not torch.isnan(loss)
    
    loss.backward()
    assert not torch.isnan(logits.grad).any()
