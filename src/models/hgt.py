from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import HGTConv

from models.model_manager import ModelManager


class HGT(ModelManager):
    """HGT (Hu et al., WWW 2020) on the whole heterogeneous graph (data.hetero): every node and edge type,
    no metapaths. Node types without features get a learned embedding."""

    name = "HGT"

    def __init__(self, cfg: dict[str, Any], data) -> None:
        super().__init__(cfg, data)
        h = data.hetero
        self.hetero = {"x": {t: x.to(self.device) for t, x in h["x"].items()}, "num_nodes": h["num_nodes"],
                       "edges": {et: e.to(self.device) for et, e in h["edges"].items()}}

    def build_network(self, graph=None) -> nn.Module:
        m = self.model_cfg
        return HGTNetwork(self.hetero, self.data.target, m["hidden"], m["heads"], m["layers"],
                          len(self.data.classes), m["dropout"])


class HGTNetwork(nn.Module):
    """per-type linear (or embedding) -> layers x HGTConv -> dropout -> linear on the target type -> logits.

    hetero: {"x": {type: features}, "num_nodes": {type: n}, "edges": {(src, rel, dst): edge_index}}.
    forward(x) uses x as the features of the target type (the rest are fixed)."""

    def __init__(self, hetero: dict, target: str, hidden: int, heads: int, layers: int, n_classes: int,
                 dropout: float = 0.5) -> None:
        super().__init__()
        self.hetero, self.target, self.dropout = hetero, target, dropout
        types = list(hetero["num_nodes"])
        self.encode = nn.ModuleDict({t: nn.Linear(hetero["x"][t].shape[1], hidden) for t in types if t in hetero["x"]})
        self.embed = nn.ModuleDict({t: nn.Embedding(hetero["num_nodes"][t], hidden)
                                    for t in types if t not in hetero["x"]})
        metadata = (types, list(hetero["edges"]))
        self.convs = nn.ModuleList(HGTConv(hidden, hidden, metadata, heads=heads) for _ in range(layers))
        self.classify = nn.Linear(hidden, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = {}
        for t, lin in self.encode.items():
            features = x if t == self.target else self.hetero["x"][t]
            h[t] = F.relu(lin(F.dropout(features, p=self.dropout, training=self.training)))
        for t, emb in self.embed.items():
            h[t] = emb.weight
        for conv in self.convs:
            h = conv(h, self.hetero["edges"])
        out = F.dropout(h[self.target], p=self.dropout, training=self.training)
        return self.classify(out)
