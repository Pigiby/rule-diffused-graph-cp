from __future__ import annotations

from typing import Any

import numpy as np
import scipy.sparse as sp
import torch
import torch.nn as nn
import torch.nn.functional as F

from models.model_manager import ModelManager


class DirGNN(ModelManager):
    """Dir-GNN (Rossi et al., LoG 2023) with Dir-GCN layers: every layer aggregates the successors and the
    predecessors of a node with separate weights,
        H' = alpha * A_out H W_out + (1 - alpha) * A_in H W_in,
    A_out = D_out^-1/2 A D_in^-1/2 (A[x, y] = 1 for an edge x -> y), A_in the same for A^T; ReLU and dropout
    between layers, jumping knowledge (concatenation of every layer) and a linear classifier."""

    name = "DirGNN"

    def __init__(self, cfg: dict[str, Any], data) -> None:
        super().__init__(cfg, data)
        A = directed_adjacency(data.edges, data.n)
        self.A_out = to_torch(directed_norm(A)).to(self.device)
        self.A_in = to_torch(directed_norm(A.T.tocsr())).to(self.device)

    def build_network(self, graph=None) -> nn.Module:
        m = self.model_cfg
        return DirGNNNetwork(self.data.x.shape[1], m["hidden"], len(self.data.classes), self.A_out, self.A_in,
                             m["layers"], m["alpha"], m["dropout"])


class DirGNNNetwork(nn.Module):

    def __init__(self, in_channels: int, hidden: int, n_classes: int, A_out: torch.Tensor, A_in: torch.Tensor,
                 layers: int = 2, alpha: float = 0.5, dropout: float = 0.5) -> None:
        super().__init__()
        self.A_out, self.A_in, self.alpha, self.dropout = A_out, A_in, alpha, dropout
        dims = [in_channels] + [hidden] * layers
        self.w_out = nn.ModuleList(nn.Linear(a, b) for a, b in zip(dims, dims[1:]))
        self.w_in = nn.ModuleList(nn.Linear(a, b) for a, b in zip(dims, dims[1:]))
        self.classify = nn.Linear(hidden * layers, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, hs = x, []
        for w_out, w_in in zip(self.w_out, self.w_in):
            h = F.dropout(h, p=self.dropout, training=self.training)
            h = (self.alpha * torch.sparse.mm(self.A_out, w_out(h))
                 + (1 - self.alpha) * torch.sparse.mm(self.A_in, w_in(h)))
            h = F.relu(h)
            hs.append(h)
        out = F.dropout(torch.cat(hs, dim=1), p=self.dropout, training=self.training)
        return self.classify(out)


def directed_adjacency(edges: torch.Tensor, n: int) -> sp.csr_matrix:
    """Binary A with A[x, y] = 1 for every edge x -> y, no self-loops."""
    src, dst = np.asarray(edges[0]), np.asarray(edges[1])
    A = sp.csr_matrix((np.ones(len(src)), (src, dst)), shape=(n, n))
    A.setdiag(0)
    A.eliminate_zeros()
    A.data[:] = 1.0
    return A


def directed_norm(A: sp.csr_matrix) -> sp.csr_matrix:
    """D_out^-1/2 A D_in^-1/2 (0 for the nodes without edges)."""
    d_out, d_in = np.asarray(A.sum(1)).ravel(), np.asarray(A.sum(0)).ravel()
    inv = lambda d: np.divide(1.0, np.sqrt(d), out=np.zeros_like(d, dtype=float), where=d > 0)  # noqa: E731
    return (sp.diags(inv(d_out)) @ A @ sp.diags(inv(d_in))).tocsr()


def to_torch(M: sp.spmatrix) -> torch.Tensor:
    M = M.tocoo()
    idx = torch.tensor(np.vstack([M.row, M.col]), dtype=torch.long)
    return torch.sparse_coo_tensor(idx, torch.tensor(M.data, dtype=torch.float32), M.shape).coalesce()
