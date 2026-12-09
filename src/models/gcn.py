from __future__ import annotations

from typing import Any

import numpy as np
import scipy.sparse as sp
import torch
import torch.nn as nn
import torch.nn.functional as F

from models.model_manager import ModelManager


class GCN(ModelManager):
    """Two-layer GCN (Kipf & Welling, ICLR 2017) on an undirected graph with self-loops. As the baseline of MAGNN
    (Fu et al., WWW 2020), it is trained on every graph of data.model_graphs() (the metapath graphs of a
    heterogeneous dataset) and the best one on val is kept."""

    name = "GCN"

    def __init__(self, cfg: dict[str, Any], data) -> None:
        super().__init__(cfg, data)
        self.adjacency = {name: normalized_adjacency(edges, data.n).to(self.device)
                          for name, edges in data.model_graphs().items()}

    def graphs(self) -> dict[str, Any]:
        return self.adjacency

    def build_network(self, graph: torch.Tensor) -> nn.Module:
        m = self.model_cfg
        return GCNNetwork(self.data.x.shape[1], m["hidden"], len(self.data.classes), graph, m["dropout"])


class GCNNetwork(nn.Module):
    """logits = A dropout(ReLU(A X W1)) W2,  A = D^-1/2 (A + I) D^-1/2."""

    def __init__(self, in_channels: int, hidden: int, n_classes: int, A: torch.Tensor, dropout: float = 0.5) -> None:
        super().__init__()
        self.A, self.dropout = A, dropout
        self.layer1 = nn.Linear(in_channels, hidden)
        self.layer2 = nn.Linear(hidden, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.dropout(x, p=self.dropout, training=self.training)
        h = F.relu(torch.sparse.mm(self.A, self.layer1(x)))
        h = F.dropout(h, p=self.dropout, training=self.training)
        return torch.sparse.mm(self.A, self.layer2(h))


def normalized_adjacency(edges: torch.Tensor, n_nodes: int) -> torch.Tensor:
    """D^-1/2 (A + I) D^-1/2 of the undirected binary graph, as a sparse torch tensor."""
    src, dst = np.asarray(edges[0]), np.asarray(edges[1])
    A = sp.csr_matrix((np.ones(len(src)), (src, dst)), shape=(n_nodes, n_nodes))
    A = ((A + A.T) > 0).astype(float)
    A = A - sp.diags(A.diagonal()) + sp.eye(n_nodes)
    d = np.asarray(A.sum(axis=1)).ravel() ** -0.5
    A = (sp.diags(d) @ A @ sp.diags(d)).tocoo()
    idx = torch.tensor(np.vstack([A.row, A.col]), dtype=torch.long)
    return torch.sparse_coo_tensor(idx, torch.tensor(A.data, dtype=torch.float32), A.shape).coalesce()
