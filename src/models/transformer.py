import torch
import torch.nn as nn
from torch import Tensor

MAX_NODES_FULL_ATTENTION = 12_000


class GraphTransformerEncoder(nn.Module):
    def __init__(
        self,
        gnn_dim: int,
        d_model: int = 64,
        nhead: int = 4,
        num_layers: int = 1,
        dim_feedforward: int = 128,
        dropout: float = 0.2,
    ):
        """
        gnn_dim:         d_g, output dim of GraphAttentionEncoder
        d_model:         transformer embedding dim
        nhead:           attention heads; must evenly divide d_model
        num_layers:      1 to start.
        dim_feedforward: 2x d_model is a reasonable default here
        dropout:         applied inside each encoder layer
        """
        super().__init__()
        assert d_model % nhead == 0, "d_model must be divisible by nhead"

        self.node_proj = nn.Linear(gnn_dim, d_model)
        self.pos_proj = nn.Linear(2, d_model)
        self.input_norm = nn.LayerNorm(d_model)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,        # pre-norm
        )
        self.encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers,
            enable_nested_tensor=False,
        )

    def forward(self, h_gnn: Tensor, pos: Tensor) -> Tensor:
        """
        h_gnn: (N, gnn_dim) - one image's node embeddings
        pos:   (N, 2) normalized centroids, SAME node order as h_gnn
        Returns: (N, d_model)
        """
        n_nodes = h_gnn.shape[0]
        if n_nodes > MAX_NODES_FULL_ATTENTION:
            raise ValueError(
                f"{n_nodes} nodes exceeds the full-attention budget of "
                f"{MAX_NODES_FULL_ATTENTION}. Use tiled processing or reduce "
                f"n_segments - see section 4.4."
            )

        h = self.input_norm(self.node_proj(h_gnn) + self.pos_proj(pos))
        h = self.encoder(h.unsqueeze(0)).squeeze(0)
        return h + self.node_proj(h_gnn)     # residual around the transformer
