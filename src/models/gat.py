from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv

from models.model_manager import ModelManager


class GAT(ModelManager):
    """Two-layer GAT (Velickovic et al., ICLR 2018) on the graph of data.edges (self-loops added by GATConv)."""

    name = "GAT"

    def __init__(self, cfg: dict[str, Any], data) -> None:
        super().__init__(cfg, data)
        self.edges = data.edges.to(self.device)

    def build_network(self) -> nn.Module:
        m = self.model_cfg
        return GATNetwork(self.data.x.shape[1], m["hidden"], m["heads"], len(self.data.classes), self.edges,
                          m["dropout"])


class GATNetwork(nn.Module):
    """dropout -> GATConv (heads x hidden, ELU) -> dropout -> GATConv (1 head) -> logits."""

    def __init__(self, in_channels: int, hidden: int, heads: int, n_classes: int, edge_index: torch.Tensor,
                 dropout: float = 0.6) -> None:
        super().__init__()
        self.edge_index, self.dropout = edge_index, dropout
        self.conv1 = GATConv(in_channels, hidden, heads=heads, dropout=dropout)
        self.conv2 = GATConv(hidden * heads, n_classes, heads=1, dropout=dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.dropout(x, p=self.dropout, training=self.training)
        h = F.elu(self.conv1(x, self.edge_index))
        h = F.dropout(h, p=self.dropout, training=self.training)
        return self.conv2(h, self.edge_index)
