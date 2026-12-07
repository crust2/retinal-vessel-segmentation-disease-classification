import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


class NodeClassifier(nn.Module):
    """Per-node MLP. Returns LOGITS - the sigmoid lives in the loss / predict_proba."""

    def __init__(self, d_model: int, hidden_dim: int = 32, dropout: float = 0.1):
        super().__init__()
        self.fc1 = nn.Linear(d_model, hidden_dim)
        self.dropout = nn.Dropout(dropout)
        self.fc2 = nn.Linear(hidden_dim, 1)

    def forward(self, h: Tensor) -> Tensor:
        """h: (N, d_model) -> (N,) logits"""
        x = F.gelu(self.fc1(h))
        x = self.dropout(x)
        return self.fc2(x).squeeze(-1)
