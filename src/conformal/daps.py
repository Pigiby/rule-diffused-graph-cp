from __future__ import annotations

from typing import Any

import numpy as np
import torch

from conformal.score_manager import ScoreManager, Weights


class DAPS(ScoreManager):
    """The base score diffused over the graph:  s_hat = (1 - λ) s + λ E,  E(v) = mean of s over the neighbours of v
    (edges in both directions; s(v) if v has none). Fixed λ = cfg["cp"]["daps_lambda"]."""

    method = "DAPS"

    def __init__(self, cfg: dict[str, Any], data, use_labels: bool = False) -> None:
        super().__init__(cfg, data, use_labels)
        self.default_weights = (self.cfg["daps_lambda"],)
        self.A, self.degree = neighbour_operator(data.edges, data.n)

    def evidence(self, s: torch.Tensor) -> list[torch.Tensor]:
        return [neighbour_mean(self.A, self.degree, s)]

    def grid(self) -> list[Weights]:
        step = self.cfg["lambda_step"]
        return [(float(lam),) for lam in np.round(np.arange(step, 1 - 1e-9, step), 6)]


def neighbour_operator(edges: torch.Tensor, n: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Binary undirected adjacency A (sparse) and the degree of every node."""
    both = torch.cat([edges, edges.flip(0)], dim=1)
    A = torch.sparse_coo_tensor(both, torch.ones(both.shape[1], dtype=torch.float64), (n, n)).coalesce()
    A = torch.sparse_coo_tensor(A.indices(), torch.ones_like(A.values()), (n, n)).coalesce()
    return A, torch.sparse.sum(A, dim=1).to_dense()


def neighbour_mean(A: torch.Tensor, degree: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    """Row v = mean of the rows of s over the neighbours of v; s(v) itself if v has no neighbour."""
    mean = torch.sparse.mm(A, s) / degree.clamp_min(1)[:, None]
    return torch.where((degree > 0)[:, None], mean, s)
