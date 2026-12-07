import torch
import torch.nn as nn
from torch import Tensor

from .gnn import GraphAttentionEncoder
from .transformer import GraphTransformerEncoder
from .classifier import NodeClassifier


class HybridVesselSegmentationModel(nn.Module):
    """GNN -> transformer -> per-node MLP. Returns LOGITS, not probabilities."""

    def __init__(
        self,
        node_feat_dim: int,
        gnn_hidden: int = 64,
        gnn_out: int = 64,
        gnn_heads: int = 4,
        gnn_layers: int = 2,
        gnn_dropout: float = 0.2,
        d_model: int = 64,
        transformer_heads: int = 4,
        transformer_layers: int = 1,
        transformer_ff_dim: int = 128,
        transformer_dropout: float = 0.2,
        classifier_hidden: int = 32,
    ):
        super().__init__()
        self.gnn = GraphAttentionEncoder(
            in_channels=node_feat_dim,
            hidden_channels=gnn_hidden,
            out_channels=gnn_out,
            heads=gnn_heads,
            num_layers=gnn_layers,
            dropout=gnn_dropout,
        )
        self.transformer = GraphTransformerEncoder(
            gnn_dim=gnn_out,
            d_model=d_model,
            nhead=transformer_heads,
            num_layers=transformer_layers,
            dim_feedforward=transformer_ff_dim,
            dropout=transformer_dropout,
        )
        self.classifier = NodeClassifier(d_model=d_model, hidden_dim=classifier_hidden)

    def forward(self, x: Tensor, edge_index: Tensor, pos: Tensor) -> Tensor:
        """
        x:          (N, node_feat_dim) node input features
        edge_index: (2, E) graph topology, int64
        pos:        (N, 2) normalized centroids in [0, 1]
        returns:    (N,) per-node vessel LOGITS
        """
        h = self.gnn(x, edge_index)
        h = self.transformer(h, pos)
        return self.classifier(h)

    @torch.no_grad()
    def predict_proba(self, x: Tensor, edge_index: Tensor, pos: Tensor) -> Tensor:
        """(N,) vessel probabilities in [0, 1]. Inference only."""
        self.eval()
        return torch.sigmoid(self.forward(x, edge_index, pos))
        
    def get_intermediate_embeddings(self, x: Tensor, edge_index: Tensor, pos: Tensor) -> dict[str, Tensor]:
        """Returns intermediate embeddings for debugging and visualization."""
        with torch.no_grad():
            h_gnn = self.gnn(x, edge_index)
            h_trans = self.transformer(h_gnn, pos)
            logits = self.classifier(h_trans)
            return {
                "h_gnn": h_gnn,
                "h_trans": h_trans,
                "logits": logits
            }
