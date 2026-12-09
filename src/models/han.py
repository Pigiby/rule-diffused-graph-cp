from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv

from models.model_manager import ModelManager


class HAN(ModelManager):
    """HAN (Wang et al., WWW 2019): node-level attention on every metapath graph, then semantic attention
    over the metapaths. Uses the metapaths of data.spec["han_metapaths"] (all of data.metapaths if absent)."""

    name = "HAN"

    def __init__(self, cfg: dict[str, Any], data) -> None:
        super().__init__(cfg, data)
        metapaths = data.spec.get("han_metapaths", data.metapaths)
        self.metapath_graphs = [data.relations[p].to(self.device) for p in metapaths]

    def build_network(self, graph=None) -> nn.Module:
        m = self.model_cfg
        return HANNetwork(self.data.x.shape[1], m["hidden"], m["heads"], len(self.data.classes), self.metapath_graphs,
                          m["semantic_hidden"], m["dropout"])


class HANNetwork(nn.Module):
    """dropout -> one GATConv per metapath (heads x hidden, ELU) -> semantic attention -> linear -> logits.

    Semantic attention: w_p = mean over nodes of q^T tanh(W z_p + b), beta = softmax(w), z = sum_p beta_p z_p."""

    def __init__(self, in_channels: int, hidden: int, heads: int, n_classes: int, graphs: list[torch.Tensor],
                 semantic_hidden: int = 128, dropout: float = 0.6) -> None:
        super().__init__()
        self.graphs, self.dropout = graphs, dropout
        self.convs = nn.ModuleList(GATConv(in_channels, hidden, heads=heads, dropout=dropout) for _ in graphs)
        self.project = nn.Linear(hidden * heads, semantic_hidden)
        self.q = nn.Linear(semantic_hidden, 1, bias=False)
        self.classify = nn.Linear(hidden * heads, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.dropout(x, p=self.dropout, training=self.training)
        z = torch.stack([F.elu(conv(x, edges)) for conv, edges in zip(self.convs, self.graphs)], dim=1)  # (n, P, d)
        w = self.q(torch.tanh(self.project(z))).mean(dim=0)                                               # (P, 1)
        beta = torch.softmax(w, dim=0)
        h = (beta.unsqueeze(0) * z).sum(dim=1)
        h = F.dropout(h, p=self.dropout, training=self.training)
        return self.classify(h)
