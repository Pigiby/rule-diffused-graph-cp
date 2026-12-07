from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

Weights = tuple[float, ...]


class ScoreManager:
    """Nonconformity score of every (node, class): small = the class fits the node.

    The base score is cfg["cp"]["score"]:
        "aps"   randomised APS: mass of the classes ranked above c + u * P(c | v),  u ~ U(0, 1)
        "1-p"   1 - P(c | v)
    A subclass adds evidence E_i computed from the base score s and mixes it in:
        s_hat = (1 - sum_i w_i) s + sum_i w_i E_i
    use_labels ("+L"): the scores of the labelled (train / val) nodes are replaced by their one-hot label
    (0 for the true class, 1 for the others) before the evidence is computed.
    """

    method = "standard"
    default_weights: Weights = ()

    def __init__(self, cfg: dict[str, Any], data, use_labels: bool = False) -> None:
        self.cfg, self.data, self.use_labels = cfg["cp"], data, use_labels
        self.score = self.cfg["score"]
        if self.score not in ("aps", "1-p"):
            raise ValueError(f'cfg["cp"]["score"] must be "aps" or "1-p", not {self.score!r}')

    @property
    def name(self) -> str:
        base = {"aps": "APS", "1-p": "1-p"}[self.score] if self.method == "standard" else self.method
        return base + ("+L" if self.use_labels else "")

    def scores(self, logits: torch.Tensor, labelled: torch.Tensor, gen: torch.Generator
               ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """The base score s (with the labels of the labelled nodes if use_labels) and the evidence computed from it."""
        p = F.softmax(logits.double(), dim=1)
        s = aps_scores(p, gen) if self.score == "aps" else 1 - p
        if self.use_labels:
            s = with_labels(s, labelled, self.data.y)
        return s, self.evidence(s)

    # ------------------------------------------------------------------------------ what a subclass changes

    def evidence(self, s: torch.Tensor) -> list[torch.Tensor]:
        """Evidence matrices (n, n_classes) computed from s, one per weight."""
        return []

    def grid(self) -> list[Weights]:
        """Weights tried when tuning (weights 0 are always tried too)."""
        return []

    def combine(self, s: torch.Tensor, evidence: list[torch.Tensor], weights: Weights) -> torch.Tensor:
        out = (1 - sum(weights)) * s
        for w, e in zip(weights, evidence):
            out = out + w * e
        return out


def aps_scores(p: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
    order = p.argsort(dim=1, descending=True)
    p_sorted = p.gather(1, order)
    mass_above = torch.empty_like(p).scatter_(1, order, p_sorted.cumsum(1) - p_sorted)
    return mass_above + torch.rand(p.shape, generator=gen, dtype=p.dtype) * p


def with_labels(s: torch.Tensor, idx: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    s = s.clone()
    s[idx] = 1.0
    s[idx, y[idx]] = 0.0
    return s


def weight_grid(step: float, n_weights: int) -> list[Weights]:
    """Every combination of n_weights values in {0, step, 2 step, ...} with sum <= 1, except all zeros."""
    values = np.round(np.arange(0, 1 + 1e-9, step), 6)
    grid = [w for w in np.array(np.meshgrid(*[values] * n_weights)).reshape(n_weights, -1).T
            if w.sum() <= 1 + 1e-9 and w.sum() > 0]
    return [tuple(float(v) for v in w) for w in grid]
