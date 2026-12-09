from __future__ import annotations

from typing import Any

import numpy as np
import scipy.sparse as sp
import torch
import torch.nn as nn
import torch.nn.functional as F

from models.model_manager import ModelManager


# ---------------------------------------------------------------------------------------------- A1, A2

def two_hop_operators(edges: torch.Tensor, n_nodes: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Row-normalised A1 and A2 as sparse torch tensors. edges: (2, m), row 0 = x, row 1 = y (x -> y)."""
    src, dst = np.asarray(edges[0]), np.asarray(edges[1])
    A1 = sp.csr_matrix((np.ones(len(src)), (dst, src)), shape=(n_nodes, n_nodes))     # A1[y, x] = 1
    A1 = _binary_no_self_loops(A1)
    A2 = _binary_no_self_loops(A1 @ A1)
    A2 = A2 - A2.multiply(A1)                                                         # remove 1-hop neighbours
    A2.eliminate_zeros()
    return _to_torch(_row_normalize(A1)), _to_torch(_row_normalize(A2))


def _binary_no_self_loops(M: sp.spmatrix) -> sp.csr_matrix:
    M = M.tocsr()
    M.data[:] = 1.0
    M = M - sp.diags(M.diagonal())
    M.eliminate_zeros()
    return M


def _row_normalize(M: sp.spmatrix) -> sp.csr_matrix:
    deg = np.asarray(M.sum(axis=1)).ravel()
    inv = np.divide(1.0, deg, out=np.zeros_like(deg, dtype=float), where=deg > 0)
    return sp.diags(inv) @ M


def _to_torch(M: sp.spmatrix) -> torch.Tensor:
    M = M.tocoo()
    idx = torch.tensor(np.vstack([M.row, M.col]), dtype=torch.long)
    return torch.sparse_coo_tensor(idx, torch.tensor(M.data, dtype=torch.float32), M.shape).coalesce()


# ---------------------------------------------------------------------------------------------- manager

class H2GCN(ModelManager):

    name = "H2GCN"

    def __init__(self, cfg: dict[str, Any], data) -> None:
        super().__init__(cfg, data)
        A1, A2 = two_hop_operators(data.edges, data.n)
        self.A1, self.A2 = A1.to(self.device), A2.to(self.device)

    def build_network(self, graph=None) -> nn.Module:
        m = self.model_cfg
        return H2GCNNetwork(self.data.x.shape[1], m["hidden"], len(self.data.classes), self.A1, self.A2,
                            k=m["k"], dropout=m["dropout"])


# ---------------------------------------------------------------------------------------------- network

class H2GCNNetwork(nn.Module):

    def __init__(self, in_channels: int, hidden: int, n_classes: int, A1: torch.Tensor, A2: torch.Tensor,
                 k: int = 2, dropout: float = 0.5) -> None:
        super().__init__()
        self.A1, self.A2, self.k, self.dropout = A1, A2, k, dropout
        self.embed = nn.Linear(in_channels, hidden)
        # r0 has hidden columns and every round doubles them: hidden * (1 + 2 + ... + 2^k)
        self.classify = nn.Linear(hidden * (2 ** (k + 1) - 1), n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        r = F.relu(self.embed(x))
        reps = [r]
        for _ in range(self.k):
            r = torch.cat([torch.sparse.mm(self.A1, r), torch.sparse.mm(self.A2, r)], dim=1)
            reps.append(r)
        h = F.dropout(torch.cat(reps, dim=1), p=self.dropout, training=self.training)
        return self.classify(h)
