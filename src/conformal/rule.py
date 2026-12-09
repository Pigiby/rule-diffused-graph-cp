from __future__ import annotations

import re
from dataclasses import dataclass

import torch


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


def rule_probabilities(head: int, body: int, pairs: torch.Tensor, y: torch.Tensor, mask: torch.Tensor
                       ) -> tuple[float, float, int, int]:
    """p+ = P(class(x) = head | (x, u) paired, class(u) = body) and p- = P(class(x) != head | paired,
    class(u) != body), over the pairs (x, u) (2, m) with both nodes in mask and labelled (nan if none), and the number
    of pairs behind each."""
    x, u = pairs
    keep = mask[x] & mask[u] & (y[x] >= 0) & (y[u] >= 0)
    cx, cu = y[x][keep], y[u][keep]
    is_body = cu == body
    p_pos = (cx[is_body] == head).double().mean().item() if is_body.any() else float("nan")
    p_neg = (cx[~is_body] != head).double().mean().item() if (~is_body).any() else float("nan")
    return p_pos, p_neg, int(is_body.sum()), int((~is_body).sum())
