from __future__ import annotations

import math
from typing import Any

import torch

from conformal.score_manager import Weights, weight_grid
from conformal.daps import DAPS, neighbour_mean


class SNAPS(DAPS):
    """DAPS plus the evidence of the most similar nodes in feature space:
    s_hat = (1 - λ - μ) s + λ K + μ E,  K(v) = similarity-weighted mean of s over the k = cfg["cp"]["knn_k"] nearest
    nodes (cosine on the features), E as DAPS. Fixed λ = μ = 1/3."""

    method = "SNAPS"

    def __init__(self, cfg: dict[str, Any], data, use_labels: bool = False) -> None:
        super().__init__(cfg, data, use_labels)
        self.default_weights = (1 / 3, 1 / 3)
        self.knn = knn_operator(data.x, self.cfg["knn_k"])

    def evidence(self, s: torch.Tensor) -> list[torch.Tensor]:
        return [torch.sparse.mm(self.knn, s), neighbour_mean(self.A, self.degree, s)]        # weights (λ, μ)

    def grid(self) -> list[Weights]:
        return weight_grid(self.cfg["lambda_step"], 2)


def knn_operator(x: torch.Tensor, k: int, chunk: int = 2048) -> torch.Tensor:
    """Sparse (n, n): row v = the k most similar nodes to v (cosine, v excluded), weights = similarity / sum."""
    xn = x.double() / x.double().norm(dim=1, keepdim=True).clamp_min(1e-12)
    n = len(x)
    vals, cols = [], []
    for start in range(0, n, chunk):
        sim = xn[start:start + chunk] @ xn.T
        rows = torch.arange(len(sim))
        sim[rows, rows + start] = -math.inf                          # not itself
        v, c = sim.topk(k, dim=1)
        vals.append(v)
        cols.append(c)
    v, c = torch.cat(vals).clamp_min(0), torch.cat(cols)
    v = v / v.sum(1, keepdim=True).clamp_min(1e-12)
    rows = torch.arange(n).repeat_interleave(k)
    return torch.sparse_coo_tensor(torch.stack([rows, c.reshape(-1)]), v.reshape(-1), (n, n)).coalesce()
