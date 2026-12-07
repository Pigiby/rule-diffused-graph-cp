from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

Weights = tuple[float, ...]


class ConformalManager:

    method = "CP"
    default_weights: Weights = ()

    def __init__(self, cfg: dict[str, Any], data, use_labels: bool = False, tuned: bool = False) -> None:
        self.cfg, self.data = cfg["cp"], data
        self.use_labels, self.tuned = use_labels, tuned
        self.name = self.method + ("+L" if use_labels else "") + ("-tuned" if tuned else "")

    # ------------------------------------------------------------------------------ what a subclass changes

    def evidence(self, s: torch.Tensor) -> list[torch.Tensor]:
        """Evidence matrices (n, n_classes) computed from the scores s, one per weight."""
        return []

    def grid(self) -> list[Weights]:
        """Weights tried when tuning (weights 0 are always tried too)."""
        return []

    def combine(self, s: torch.Tensor, evidence: list[torch.Tensor], weights: Weights) -> torch.Tensor:
        out = (1 - sum(weights)) * s
        for w, e in zip(weights, evidence):
            out = out + w * e
        return out

    # ------------------------------------------------------------------------------ shared

    def run(self, logits: torch.Tensor, train: torch.Tensor, val: torch.Tensor, test: torch.Tensor,
            seed: int) -> dict[str, Any]:
        y = self.data.y
        gen = torch.Generator().manual_seed(seed)
        s = aps_scores(logits, gen)
        if self.use_labels:
            s = with_labels(s, torch.cat([train, val]), y)
        ev = self.evidence(s)

        perm = test[torch.randperm(len(test), generator=gen)]
        if self.tuned:
            n_tune = min(self.cfg["max_tune"], len(train))
            tune, pool = perm[:n_tune], perm[n_tune:]
            weights = self.tune(s, ev, tune)
        else:
            pool, weights = perm, self.default_weights
        s_hat, y_pool = self.combine(s, ev, weights)[pool], y[pool]

        n_cal = min(self.cfg["max_calib"], len(test) // 2)
        rows = []
        for _ in range(self.cfg["n_iters"]):
            p = torch.randperm(len(pool), generator=gen)
            cal, ev_nodes = p[:n_cal], p[n_cal:]
            q = threshold(s_hat[cal, y_pool[cal]], self.cfg["coverage"])
            rows.append(set_metrics(s_hat[ev_nodes] <= q, y_pool[ev_nodes]))

        out: dict[str, Any] = {"method": self.name, "weights": weights}
        for key in rows[0]:
            values = [r[key] for r in rows]
            out[key], out[f"{key}_std"] = float(np.mean(values)), float(np.std(values))
        return out

    def tune(self, s: torch.Tensor, ev: list[torch.Tensor], tune: torch.Tensor) -> Weights:
        """The weights of the grid with the smallest objective on the tune nodes (calibrated on themselves)."""
        y = self.data.y[tune]
        s_t, ev_t = s[tune], [e[tune] for e in ev]

        def size_and_hit(weights: Weights) -> tuple[float, float]:
            sc = self.combine(s_t, ev_t, weights)
            q = threshold(sc[torch.arange(len(y)), y], self.cfg["coverage"])
            m = set_metrics(sc <= q, y)
            return m["set_size"], m["singleton_hit"]

        zero = (0.0,) * len(self.default_weights)
        size0, hit0 = size_and_hit(zero)
        hit0 = max(hit0, 1 / len(y))

        def objective(size: float, hit: float) -> float:
            return size / size0 - self.cfg["w_singleton"] * hit / hit0

        best_value, best = objective(size0, hit0), zero
        for weights in self.grid():
            value = objective(*size_and_hit(weights))
            if value < best_value:
                best_value, best = value, weights
        return best


# ---------------------------------------------------------------------------------------------- helpers

def aps_scores(logits: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
    """Randomised APS: s(v, c) = mass of the classes ranked above c + u * P(c | v), u ~ U(0, 1)."""
    p = F.softmax(logits.double(), dim=1)
    order = p.argsort(dim=1, descending=True)
    p_sorted = p.gather(1, order)
    mass_above = torch.empty_like(p).scatter_(1, order, p_sorted.cumsum(1) - p_sorted)
    return mass_above + torch.rand(p.shape, generator=gen, dtype=p.dtype) * p


def with_labels(s: torch.Tensor, idx: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """The scores of the nodes idx replaced by their one-hot label: 0 for the true class, 1 for the others."""
    s = s.clone()
    s[idx] = 1.0
    s[idx, y[idx]] = 0.0
    return s


def threshold(cal_scores: torch.Tensor, coverage: float) -> float:
    """The ceil((n + 1) * coverage)-th smallest calibration score (the largest one if that exceeds n)."""
    n = len(cal_scores)
    k = min(math.ceil((n + 1) * coverage), n)
    return float(torch.kthvalue(cal_scores, k).values)


def set_metrics(pred: torch.Tensor, y: torch.Tensor) -> dict[str, float]:
    """pred: (n, n_classes) boolean prediction sets."""
    sizes = pred.sum(1)
    hit = pred[torch.arange(len(y)), y]
    return {"coverage": hit.double().mean().item(),
            "set_size": sizes.double().mean().item(),
            "singleton_hit": ((sizes == 1) & hit).double().mean().item()}


def weight_grid(step: float, n_weights: int) -> list[Weights]:
    """Every combination of n_weights values in {0, step, 2 step, ...} with sum <= 1, except all zeros."""
    values = np.round(np.arange(0, 1 + 1e-9, step), 6)
    grid = [w for w in np.array(np.meshgrid(*[values] * n_weights)).reshape(n_weights, -1).T
            if w.sum() <= 1 + 1e-9 and w.sum() > 0]
    return [tuple(float(v) for v in w) for w in grid]
