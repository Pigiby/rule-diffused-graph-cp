from __future__ import annotations

import re
from typing import Any

import numpy as np
import torch

from conformal.conformal_manager import ConformalManager, Weights

RULE_PATTERN = re.compile(r"has_label\((\w+),(\w+)\) <= edge\((\w+),(\w+)\), has_label\((\w+),(\w+)\)")


class RULE(ConformalManager):
    """APS score diffused along the rules  has_label(X,a) <= edge(X,Y), has_label(Y,b):
    E(v, a) = mean over the rules with head a of the mean of s(u, b) over the nodes u that the edge atom links to v
    (successors for edge(X,Y), predecessors for edge(Y,X); s(v, a) if there is none); E(v, a) = s(v, a) for the
    classes that head no rule.  s_hat = (1 - λ) s + λ E."""

    method = "RULE"

    def __init__(self, cfg: dict[str, Any], data, use_labels: bool = False, tuned: bool = False) -> None:
        super().__init__(cfg, data, use_labels, tuned)
        self.default_weights = (self.cfg["rule_lambda"],)
        self.rules = [parse_rule(r, data.classes) for r in data.rules]       # (head class, body class, direction)
        self.operators = {d: directed_operator(data.edges if d == "successors" else data.edges.flip(0), data.n)
                          for d in {direction for _, _, direction in self.rules}}

    def evidence(self, s: torch.Tensor) -> list[torch.Tensor]:
        total, count = torch.zeros_like(s), torch.zeros(s.shape[1], dtype=s.dtype)
        for a, b, direction in self.rules:
            A, degree = self.operators[direction]
            mean_b = torch.sparse.mm(A, s[:, [b]]).squeeze(1) / degree.clamp_min(1)
            total[:, a] += torch.where(degree > 0, mean_b, s[:, a])
            count[a] += 1
        return [torch.where(count > 0, total / count.clamp_min(1), s)]

    def grid(self) -> list[Weights]:
        step = self.cfg["lambda_step"]
        return [(float(lam),) for lam in np.round(np.arange(step, 1 - 1e-9, step), 6)]


def parse_rule(text: str, classes: list[str]) -> tuple[int, int, str]:
    """(head class, body class, "successors" | "predecessors") of  has_label(X,a) <= edge(.,.), has_label(Y,b)."""
    m = RULE_PATTERN.fullmatch(text.strip())
    if m is None:
        raise ValueError(f"not a rule has_label(X,a) <= edge(X,Y), has_label(Y,b): {text}")
    x, a, e1, e2, y, b = m.groups()
    if (e1, e2) == (x, y):
        direction = "successors"
    elif (e1, e2) == (y, x):
        direction = "predecessors"
    else:
        raise ValueError(f"the edge atom does not link X and Y: {text}")
    return classes.index(a), classes.index(b), direction


def directed_operator(edges: torch.Tensor, n: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Binary A (sparse) with A[v, u] = 1 for every edge v -> u, and the out-degree of every node."""
    A = torch.sparse_coo_tensor(edges, torch.ones(edges.shape[1], dtype=torch.float64), (n, n)).coalesce()
    A = torch.sparse_coo_tensor(A.indices(), torch.ones_like(A.values()), (n, n)).coalesce()
    return A, torch.sparse.sum(A, dim=1).to_dense()
