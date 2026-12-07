import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch_geometric.nn import GATv2Conv


class GraphAttentionEncoder(nn.Module):
    def __init__(
        self,
        in_channels: int,
        hidden_channels: int = 64,
        out_channels: int = 64,
        heads: int = 4,
        num_layers: int = 2,
        dropout: float = 0.2,
    ):
        """
        in_channels:     F, node input feature dim
        hidden_channels: per-head output size for intermediate layers
        out_channels:    final node embedding dim (d_g), single head
        heads:           attention heads for intermediate layers
        num_layers:      2 or 3
        dropout:         attention dropout (inside GATv2Conv) and inter-layer
        """
        super().__init__()
        assert num_layers in (2, 3), "keep the GNN shallow - 2 or 3 layers"
        self.dropout = dropout

        self.layers = nn.ModuleList()
        self.norms = nn.ModuleList()

        self.layers.append(
            GATv2Conv(in_channels, hidden_channels, heads=heads, concat=True, dropout=dropout)
        )
        current_dim = hidden_channels * heads
        self.norms.append(nn.LayerNorm(current_dim))

        if num_layers == 3:
            self.layers.append(
                GATv2Conv(current_dim, hidden_channels, heads=heads, concat=True, dropout=dropout)
            )
            current_dim = hidden_channels * heads
            self.norms.append(nn.LayerNorm(current_dim))

        self.layers.append(
            GATv2Conv(current_dim, out_channels, heads=1, concat=False, dropout=dropout)
        )

    def forward(self, x: Tensor, edge_index: Tensor) -> Tensor:
        """x: (N, in_channels), edge_index: (2, E) -> (N, out_channels)"""
        h = x
        for i, layer in enumerate(self.layers):
            h = layer(h, edge_index)
            if i < len(self.layers) - 1:
                h = self.norms[i](h)
                h = F.gelu(h)
                h = F.dropout(h, p=self.dropout, training=self.training)
        return h
