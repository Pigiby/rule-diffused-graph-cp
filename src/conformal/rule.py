from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from conformal.score_manager import ScoreManager, Weights


class RULE(ScoreManager):
    """The base score diffused along the rules  has_label(X,a) <= edge(X,Y), has_label(Y,b)  of the graph
    (data.rules, read with RuleParser):  s_hat = (1 - λ) s + λ E, where
    E(v, a) = mean over the rules with head a of the mean of s(u, b) over the nodes u that the edge atom links to v
    (successors for edge(X,Y), predecessors for edge(Y,X); s(v, a) if there is none), and E(v, a) = s(v, a) for the
    classes that head no rule. Fixed λ = cfg["cp"]["rule_lambda"]."""

    method = "RULE"

    def __init__(self, cfg: dict[str, Any], data, use_labels: bool = False) -> None:
        super().__init__(cfg, data, use_labels)
        self.default_weights = (self.cfg["rule_lambda"],)
        self.rules = RuleParser(data.classes).read(data.rules)
        self.operators = {r.direction: directed_operator(data.edges if r.direction == "successors"
                                                         else data.edges.flip(0), data.n)
                          for r in self.rules}

    def evidence(self, s: torch.Tensor) -> list[torch.Tensor]:
        total, count = torch.zeros_like(s), torch.zeros(s.shape[1], dtype=s.dtype)
        for r in self.rules:
            A, degree = self.operators[r.direction]
            mean_body = torch.sparse.mm(A, s[:, [r.body_class]]).squeeze(1) / degree.clamp_min(1)
            total[:, r.head_class] += torch.where(degree > 0, mean_body, s[:, r.head_class])
            count[r.head_class] += 1
        return [torch.where(count > 0, total / count.clamp_min(1), s)]

    def grid(self) -> list[Weights]:
        step = self.cfg["lambda_step"]
        return [(float(lam),) for lam in np.round(np.arange(step, 1 - 1e-9, step), 6)]


@dataclass(frozen=True)
class Rule:
    head_class: int          # a in has_label(X,a)
    body_class: int          # b in has_label(Y,b)
    direction: str           # "successors" for edge(X,Y), "predecessors" for edge(Y,X)
    text: str


class RuleParser:
    """Reads rules  has_label(X,a) <= edge(X,Y), has_label(Y,b)  (or edge(Y,X)) with class names in `classes`."""

    PATTERN = re.compile(r"has_label\((\w+),(\w+)\) <= edge\((\w+),(\w+)\), has_label\((\w+),(\w+)\)")

    def __init__(self, classes: list[str]) -> None:
        self.index = {c: i for i, c in enumerate(classes)}

    def read(self, texts: list[str]) -> list[Rule]:
        return [self.parse(t) for t in texts]

    def parse(self, text: str) -> Rule:
        m = self.PATTERN.fullmatch(text.strip())
        if m is None:
            raise ValueError(f"not a rule has_label(X,a) <= edge(X,Y), has_label(Y,b): {text}")
        x, a, e1, e2, y, b = m.groups()
        if (e1, e2) == (x, y):
            direction = "successors"
        elif (e1, e2) == (y, x):
            direction = "predecessors"
        else:
            raise ValueError(f"the edge atom does not link X and Y: {text}")
        if a not in self.index or b not in self.index:
            raise ValueError(f"unknown class in {text}")
        return Rule(self.index[a], self.index[b], direction, text)


def directed_operator(edges: torch.Tensor, n: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Binary A (sparse) with A[v, u] = 1 for every edge v -> u, and the out-degree of every node."""
    A = torch.sparse_coo_tensor(edges, torch.ones(edges.shape[1], dtype=torch.float64), (n, n)).coalesce()
    A = torch.sparse_coo_tensor(A.indices(), torch.ones_like(A.values()), (n, n)).coalesce()
    return A, torch.sparse.sum(A, dim=1).to_dense()
