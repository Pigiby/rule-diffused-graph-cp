from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch

from conformal.score_manager import ScoreManager, Weights


class ConformalManager:
    """Split conformal prediction with the score of a ScoreManager, its weights fixed or tuned.

    tuned: the weights minimise  size(w) / size(0) - w_singleton * hit(w) / hit(0)  on a tune set of
    min(max_tune, |train|) test nodes; calibration and evaluation use the other test nodes.
    n_iters times on the remaining test nodes: random calibration (min(max_calib, half of the test nodes)) /
    evaluation partition, threshold q = the ceil((n + 1) coverage)-th smallest calibration score of the true class,
    prediction set = the classes with score <= q; coverage, set_size, singleton_hit on the evaluation nodes.
    """

    def __init__(self, cfg: dict[str, Any], scorer: ScoreManager, tuned: bool = False) -> None:
        self.cfg, self.scorer, self.tuned = cfg["cp"], scorer, tuned
        self.name = scorer.name + ("-tuned" if tuned else "")

    def run(self, logits: torch.Tensor, train: torch.Tensor, val: torch.Tensor, test: torch.Tensor,
            seed: int, coverage: float | None = None) -> dict[str, Any]:
        """coverage: the target 1 - alpha (default cfg["cp"]["coverage"])."""
        coverage = self.cfg["coverage"] if coverage is None else coverage
        y = self.scorer.data.y
        gen = torch.Generator().manual_seed(seed)
        s, ev = self.scorer.scores(logits, torch.cat([train, val]), gen)

        perm = test[torch.randperm(len(test), generator=gen)]
        if self.tuned:
            n_tune = min(self.cfg["max_tune"], len(train))
            tune, pool = perm[:n_tune], perm[n_tune:]
            weights = self.tune(s, ev, tune, coverage)
        else:
            pool, weights = perm, self.scorer.default_weights
        s_hat, y_pool = self.scorer.combine(s, ev, weights)[pool], y[pool]

        n_cal = min(self.cfg["max_calib"], len(test) // 2)
        rows = []
        for _ in range(self.cfg["n_iters"]):
            p = torch.randperm(len(pool), generator=gen)
            cal, ev_nodes = p[:n_cal], p[n_cal:]
            q = threshold(s_hat[cal, y_pool[cal]], coverage)
            rows.append(set_metrics(s_hat[ev_nodes] <= q, y_pool[ev_nodes]))

        out: dict[str, Any] = {"method": self.name, "score": self.scorer.score, "weights": weights}
        for key in rows[0]:
            values = [r[key] for r in rows]
            out[key], out[f"{key}_std"] = float(np.mean(values)), float(np.std(values))
        return out

    def tune(self, s: torch.Tensor, ev: list[torch.Tensor], tune: torch.Tensor, coverage: float) -> Weights:
        """The weights of the scorer's grid with the smallest objective on the tune nodes (calibrated on themselves)."""
        y = self.scorer.data.y[tune]
        s_t, ev_t = s[tune], [e[tune] for e in ev]

        def size_and_hit(weights: Weights) -> tuple[float, float]:
            sc = self.scorer.combine(s_t, ev_t, weights)
            q = threshold(sc[torch.arange(len(y)), y], coverage)
            m = set_metrics(sc <= q, y)
            return m["set_size"], m["singleton_hit"]

        zero = (0.0,) * len(self.scorer.default_weights)
        size0, hit0 = size_and_hit(zero)
        hit0 = max(hit0, 1 / len(y))

        def objective(size: float, hit: float) -> float:
            return size / size0 - self.cfg["w_singleton"] * hit / hit0

        best_value, best = objective(size0, hit0), zero
        for weights in self.scorer.grid():
            value = objective(*size_and_hit(weights))
            if value < best_value:
                best_value, best = value, weights
        return best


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
