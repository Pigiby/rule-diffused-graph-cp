from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from conformal.score_manager import ScoreManager, Weights


class RULE(ScoreManager):
    """The base score diffused along the rules  has_label(X,a) <= R(X,Y), has_label(Y,b)  of the graph
    (data.rules, read with RuleParser; R is one of data.relations):  s_hat = (1 - λ) s + λ E, where
    E(v, a) = mean over the rules with head a of the mean of s(u, b) over the nodes u that the atom R links to v
    (R(X,Y): u with an edge v -> u; R(Y,X): u with an edge u -> v; s(v, a) if there is none), and E(v, a) = s(v, a)
    for the classes that head no rule. Fixed λ = cfg["cp"]["rule_lambda"].
    The rules are read again at every call, so they can change between splits (e.g. mined on the labelled nodes)."""

    method = "RULE"

    def __init__(self, cfg: dict[str, Any], data, use_labels: bool = False) -> None:
        super().__init__(cfg, data, use_labels)
        self.default_weights = (self.cfg["rule_lambda"],)
        self.parser = RuleParser(data.classes, list(data.relations))
        self.operators: dict[tuple[str, str], tuple[torch.Tensor, torch.Tensor]] = {}

    def operator(self, rule: Rule) -> tuple[torch.Tensor, torch.Tensor]:
        key = (rule.relation, rule.direction)
        if key not in self.operators:
            edges = self.data.relations[rule.relation]
            self.operators[key] = directed_operator(edges if rule.direction == "successors" else edges.flip(0),
                                                    self.data.n)
        return self.operators[key]

    def evidence(self, s: torch.Tensor) -> list[torch.Tensor]:
        total, count = torch.zeros_like(s), torch.zeros(s.shape[1], dtype=s.dtype)
        for r in self.parser.read(self.data.rules):
            A, degree = self.operator(r)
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
    relation: str            # R in R(X,Y) / R(Y,X)
    direction: str           # "successors" for R(X,Y), "predecessors" for R(Y,X)
    text: str


class RuleParser:
    """Reads rules  has_label(X,a) <= R(X,Y), has_label(Y,b)  (or R(Y,X)), with a, b in `classes` and R in
    `relations`."""

    PATTERN = re.compile(r"has_label\((\w+),(\w+)\) <= (\w+)\((\w+),(\w+)\), has_label\((\w+),(\w+)\)")

    def __init__(self, classes: list[str], relations: list[str]) -> None:
        self.index = {c: i for i, c in enumerate(classes)}
        self.relations = set(relations)

    def read(self, texts: list[str]) -> list[Rule]:
        return [self.parse(t) for t in texts]

    def parse(self, text: str) -> Rule:
        m = self.PATTERN.fullmatch(text.strip())
        if m is None:
            raise ValueError(f"not a rule has_label(X,a) <= R(X,Y), has_label(Y,b): {text}")
        x, a, relation, e1, e2, y, b = m.groups()
        if relation not in self.relations:
            raise ValueError(f"unknown relation {relation} in {text}")
        if (e1, e2) == (x, y):
            direction = "successors"
        elif (e1, e2) == (y, x):
            direction = "predecessors"
        else:
            raise ValueError(f"the {relation} atom does not link X and Y: {text}")
        if a not in self.index or b not in self.index:
            raise ValueError(f"unknown class in {text}")
        return Rule(self.index[a], self.index[b], relation, direction, text)


def directed_operator(edges: torch.Tensor, n: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Binary A (sparse) with A[v, u] = 1 for every edge v -> u, and the out-degree of every node."""
    A = torch.sparse_coo_tensor(edges, torch.ones(edges.shape[1], dtype=torch.float64), (n, n)).coalesce()
    A = torch.sparse_coo_tensor(A.indices(), torch.ones_like(A.values()), (n, n)).coalesce()
    return A, torch.sparse.sum(A, dim=1).to_dense()
