from __future__ import annotations

from typing import Any

import numpy as np

from graphs.graph import EDGE, LABEL, GraphDataManager


class HeterophilicDataManager(GraphDataManager):
    """Created once from the config; set_parameters picks one configuration, generate builds its graph."""

    def set_parameters(self, n_nodes: int, out_degree: int,
                       p1_pos: float, p1_neg: float, p2_pos: float, p2_neg: float) -> None:
        """Choose the configuration: size of the graph and strength of the two rules (kx, ky from cfg["rules"])."""
        self.params = dict(n_nodes=n_nodes, out_degree=out_degree,
                           p1_pos=p1_pos, p1_neg=p1_neg, p2_pos=p2_pos, p2_neg=p2_neg)
        self.name = f"n{n_nodes}_d{out_degree}_p1-{p1_pos:.2f}-{p1_neg:.2f}_p2-{p2_pos:.2f}-{p2_neg:.2f}"
        r1, r2 = self.cfg["rules"]
        self.rule_specs = [{**r1, "pos": p1_pos, "neg": p1_neg}, {**r2, "pos": p2_pos, "neg": p2_neg}]

    def generate(self) -> bool:
        """Build the graph of the current parameters. False if they are infeasible (reason in self.infeasible)."""
        cfg, params = self.cfg, self.params

        # 1. the matrix S that makes the rules hold
        try:
            self.S = rule_matrix(cfg["n_classes"], self.rule_specs)
        except ValueError as e:
            self.infeasible = str(e)
            return False
        self.infeasible = None

        # 2. the graph
        gc = cfg["graph"]
        try:
            labels, features, edge_index = generate_graph(
                params["n_nodes"], cfg["n_classes"], params["out_degree"], self.S,
                gc["n_features"], gc["centroid_scale"], gc["seed"])
        except ValueError as e:
            self.infeasible = str(e)
            return False
        self.set_graph(labels, features, edge_index, cfg["n_classes"])

        # 3. realised statistics and the planted rules as text
        self.info = {**params, **rule_stats(labels, edge_index, self.rule_specs)}
        self.rules = [f"{LABEL}(X,{self.classes[r['kx']]}) <= {EDGE}(X,Y), {LABEL}(Y,{self.classes[r['ky']]})"
                      for r in self.rule_specs]
        return True


# ---------------------------------------------------------------------------------------------- the matrix S

def rule_matrix(n_classes: int, rules: list[dict[str, Any]]) -> np.ndarray:
    """S[a, b] = P(class(x) = a | x -> y, class(y) = b). Raises ValueError if the rules cannot hold together.

    Rule column (b = ky of a rule):   kx gets pos, the other classes share 1 - pos equally.     -> pos holds
    Neutral column (any other b):     kx gets a mass s chosen so that neg holds, the classes that are
                                      no kx share what is left equally.
    neg = mean over the columns b != ky of P(x != kx), so kx needs total mass (K - 1)(1 - neg) in those
    columns; what the other rule columns do not give is split equally over the neutral columns.
    """
    K = n_classes
    S = np.zeros((K, K))
    rule_cols = {r["ky"]: r["kx"] for r in rules}
    if len(rule_cols) < len(rules):
        raise ValueError("two rules have the same ky")

    for r in rules:
        S[:, r["ky"]] = (1 - r["pos"]) / (K - 1)
        S[r["kx"], r["ky"]] = r["pos"]

    neutral = [b for b in range(K) if b not in rule_cols]
    mass: dict[int, float] = {}                                     # kx -> mass in every neutral column
    for r in rules:
        kx, ky = r["kx"], r["ky"]
        given = sum(S[kx, b] for b in rule_cols if b != ky)
        need = (K - 1) * (1 - r["neg"]) - given
        if not neutral:
            if not np.isclose(need, 0):
                raise ValueError(f"no neutral column: neg of rule {r} is fixed by the pos values")
            continue
        s = need / len(neutral)
        if kx in mass and not np.isclose(mass[kx], s):
            raise ValueError(f"class {kx} is the kx of two rules that need different masses")
        if s < -1e-9:
            raise ValueError(f"rule {r}: class {kx} would need a negative mass {s:.3f} in the neutral columns")
        mass[kx] = max(s, 0.0)

    others = [a for a in range(K) if a not in mass]
    left = 1 - sum(mass.values())
    if left < -1e-9 or (not others and not np.isclose(left, 0)):
        raise ValueError(f"a neutral column cannot sum to 1 (mass of the kx classes {1 - left:.3f})")
    for b in neutral:
        for kx, s in mass.items():
            S[kx, b] = s
        if others:
            S[others, b] = max(left, 0.0) / len(others)
    return S


# ---------------------------------------------------------------------------------------------- the graph

def generate_graph(n_nodes: int, n_classes: int, out_degree: float, S: np.ndarray, n_features: int,
                   centroid_scale: float, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """labels (n,), features (n, n_features), edge_index (2, m).

    labels      uniform over the classes
    edges       directed ER per block (directed SBM): every ordered pair x != y with class(x) = a, class(y) = b
                gets the edge x -> y independently with p_ab = d S[a, b] / (n_a - [a = b]), d = out_degree.
                A class-b node then has on average d S[a, b] predecessors of class a, so the expected in-degree is d
                (≈ Poisson(d)) and P(class(x) = a | x -> y, class(y) = b) = S[a, b]; the out-degree of a class-a
                node has mean sum_b p_ab (n_b - [a = b]), which depends on the class
    features    class centroid ~ N(0, centroid_scale^2) + N(0, 1) noise
    """
    rng = np.random.default_rng(seed)
    labels = rng.choice(n_classes, size=n_nodes, p=np.ones(n_classes) / n_classes)
    members = [np.flatnonzero(labels == c) for c in range(n_classes)]
    sizes = np.array([len(m) for m in members])
    if np.any(sizes[S.sum(1) > 0] == 0):
        raise ValueError("a class with predecessor mass has no node: raise n_nodes")

    cand = sizes[:, None] - np.eye(n_classes, dtype=int)                 # candidate predecessors of a class-b node
    P = np.divide(out_degree * S, cand, out=np.zeros_like(S), where=cand > 0)
    if np.any(P > 1):
        raise ValueError(f"p_ab > 1 (max {P.max():.2f}): raise n_nodes or lower the degree")

    src, dst = [], []
    for a in range(n_classes):
        for b in range(n_classes):
            na, nb = sizes[a], sizes[b]
            n_pairs = na * nb - (na if a == b else 0)                    # ordered pairs x != y of the block
            if n_pairs == 0 or P[a, b] == 0:
                continue
            m = rng.binomial(n_pairs, P[a, b])                           # G(n, p): number of edges of the block ...
            k = rng.choice(n_pairs, size=m, replace=False)               # ... then a uniform set of m distinct pairs
            if a == b:                                                   # pair index -> (i, j), skipping j = i
                i, j = k // (na - 1), k % (na - 1)
                j = j + (j >= i)
            else:
                i, j = k // nb, k % nb
            src.append(members[a][i])
            dst.append(members[b][j])
    edge_index = np.stack([np.concatenate(src), np.concatenate(dst)]).astype(np.int64)

    feat_rng = np.random.default_rng(seed)
    centroids = feat_rng.normal(0.0, centroid_scale, size=(n_classes, n_features))
    features = (centroids[labels] + feat_rng.normal(0.0, 1.0, size=(n_nodes, n_features))).astype(np.float32)
    return labels, features, edge_index


# ---------------------------------------------------------------------------------------------- statistics

def rule_stats(labels: np.ndarray, edge_index: np.ndarray, rules: list[dict[str, Any]]) -> dict[str, float]:
    """For every rule (r1, r2), the realised pos, neg and converse
    P(class(y) = ky | x -> y, class(x) = kx)."""
    cx, cy = labels[edge_index[0]], labels[edge_index[1]]
    out: dict[str, float] = {}
    for i, r in enumerate(rules, 1):
        out[f"r{i}_pos_realised"] = float((cx[cy == r["ky"]] == r["kx"]).mean())
        out[f"r{i}_neg_realised"] = float((cx[cy != r["ky"]] != r["kx"]).mean())
        out[f"r{i}_converse_realised"] = float((cy[cx == r["kx"]] == r["ky"]).mean())
    return out

