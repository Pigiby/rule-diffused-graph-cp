"""Binary conformal prediction for link prediction: every test pair X = (u, a) is classified no_link (0) / link (1).

Base score: randomised APS on (1 - p, p), p = sigmoid(z_u . z_a); a known link (observed or validation interaction)
gets its label as score (s(link) = 0, s(no_link) = 1).

Rules (the metapaths of MAGNN, X = (U1, A2), Y the diffused pair):
    UU    interacts(U1,A2) :- friend(U1,U2), interacts(U2,A2).                               user side
    UAU   interacts(U1,A2) :- interacts(U1,A1), interacts(U2,A1), interacts(U2,A2).          user side
    UATAU interacts(U1,A2) :- interacts(U1,A1), has_tag(A1,T), has_tag(A3,T), interacts(U2,A3), interacts(U2,A2).
    AUA   interacts(U1,A2) :- interacts(U1,A1), interacts(U2,A1), interacts(U2,A2).          artist side
    ATA   interacts(U1,A2) :- interacts(U1,A1), has_tag(A1,T), has_tag(A2,T).               artist side
    AUUA  interacts(U1,A2) :- interacts(U1,A1), interacts(U2,A1), friend(U2,U3), interacts(U3,A2).   artist side
A user-side rule pairs X with Y = (U2, A2), U2 among the users paired with U1; an artist-side rule with Y = (U1, A1),
A1 among the artists paired with A2. UU: the friends, mean; the other rules: the cfg["rules"]["topk"] users
(artists) with most metapath instances in the observed graph, weighted by their number. DT(X, c) = sum_Y w s(Y, c).
The rules (head link) diffuse the link score only.
    hop (DAPS)  at most hop_k users at the smallest hop distance (the friends, or the users sharing an artist),
                mean; both classes
    sim (SNAPS) the knn_k most similar users (cosine of the SVD features of the observed interactions),
                similarity weights; both classes
evi(R) = P(X link | R(X,Y), Y link) on the validation pairs (Y link: a known link other than X); the rules with
evi < cfg["rules"]["min_evi"] are dropped.

Diffused score: "tuned" s_hat = (1 - sum_c w_c) s + sum_c w_c E_c (E_c: mean of the DT of the rules of component c,
s where a rule pairs X with nothing); "evi" s_hat = (1 - beta) s + beta sum_R evi_R DT_R / sum_R evi_R over the
rules of the class that pair X with something. Fixed weights (daps_lambda, rule_lambda, 1 / (n + 1)) or tuned on
max_tune test pairs (size / size_0 - w_singleton hit / hit_0). n_iters calibration (max_calib) / evaluation
partitions of the other test pairs: coverage, set size, singleton hit.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import scipy.sparse as sp
import torch
from scipy.sparse.linalg import svds

from conformal.conformal_manager import set_metrics, threshold
from conformal.score_manager import weight_grid
from graphs.link_prediction import binary_csr

RULES = ["UU", "UAU", "UATAU", "AUA", "ATA", "AUUA"]
USER_SIDE = {"UU", "UAU", "UATAU", "hop", "sim"}
COMPONENT = {**{r: "rule" for r in RULES}, "hop": "hom", "sim": "sim"}
LINK = 1
NAMES = {(): "APS", ("hom",): "DAPS", ("hom", "sim"): "SNAPS", ("rule",): "RULE", ("rule", "hom"): "RULE+H",
         ("rule", "sim"): "RULE+S", ("rule", "hom", "sim"): "RULE+H+S"}
EXPERIMENTS = [((), "tuned"), (("hom",), "tuned"), (("hom", "sim"), "tuned"), (("hom", "sim"), "evi"),
               (("rule",), "tuned"), (("rule",), "evi"), (("rule", "hom"), "tuned"), (("rule", "hom"), "evi"),
               (("rule", "sim"), "tuned"), (("rule", "sim"), "evi"), (("rule", "hom", "sim"), "tuned"),
               (("rule", "hom", "sim"), "evi")]


class Operator:
    """A rule: W (rows sum to 1 or 0) on the users or on the artists."""

    def __init__(self, name: str, W: sp.spmatrix) -> None:
        self.name, self.component = name, COMPONENT[name]
        self.side = "user" if name in USER_SIDE else "artist"
        W = W.tocsr()
        W.eliminate_zeros()
        rows = np.asarray(W.sum(1)).ravel()
        self.W = (sp.diags(np.where(rows > 0, 1 / np.maximum(rows, 1e-300), 0.0)) @ W).tocsr()

    def neighbours(self, u: np.ndarray, a: np.ndarray):
        """The pairs Y of the pairs X = (u, a): (index of X, user of Y, artist of Y, weight), whether X has any."""
        W = self.W
        src = u if self.side == "user" else a
        start, end = W.indptr[src], W.indptr[src + 1]
        row = np.repeat(np.arange(len(u)), end - start)
        nz = np.concatenate([np.arange(s, e) for s, e in zip(start, end)]) if len(u) else np.zeros(0, np.int64)
        nb = W.indices[nz]
        yu, ya = (nb, a[row]) if self.side == "user" else (u[row], nb)
        return row, yu, ya, W.data[nz], end > start


def topk_rows(M: sp.spmatrix, k: int, right: sp.spmatrix | None = None, chunk: int = 1024) -> sp.csr_matrix:
    """The k largest entries of every row of M (of M @ right, by chunks of rows), the diagonal excluded."""
    M = M.tocsr()
    n = M.shape[0]
    shape = (n, M.shape[1] if right is None else right.shape[1])
    rows, cols, vals = [], [], []
    for start in range(0, n, chunk):
        block = M[start:start + chunk]
        block = (block if right is None else block @ right).toarray()
        r = np.arange(len(block))
        if shape[0] == shape[1]:
            block[r, r + start] = 0
        kk = min(k, block.shape[1])
        idx = np.argpartition(-block, kk - 1, axis=1)[:, :kk]
        v = np.take_along_axis(block, idx, 1)
        keep = v > 0
        rows.append(np.repeat(r + start, kk)[keep.ravel()])
        cols.append(idx[keep])
        vals.append(v[keep])
    return sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=shape)


def build_operators(cfg: dict[str, Any], s, rng: np.random.Generator) -> dict[str, Operator]:
    UA, FR, AT = s.UA, s.adjacency[("user", "user")], s.adjacency[("artist", "tag")]
    k, cp, nu = cfg["rules"]["topk"], cfg["cp"], s.n_users
    ops = {"UU": FR,
           "UAU": topk_rows(UA @ UA.T, k),
           "UATAU": topk_rows(sp.csr_matrix((UA @ AT).toarray() @ (AT.T @ UA.T).toarray()), k),
           "AUA": topk_rows(UA.T.tocsr(), k, right=UA),
           "ATA": topk_rows(AT, k, right=AT.T.tocsr()),
           "AUUA": topk_rows((UA.T @ FR).tocsr(), k, right=UA)}
    # DAPS: the friends, or the users sharing an artist if none; at most hop_k at random
    co = (UA @ UA.T).tolil()
    co.setdiag(0)
    co = co.tocsr()
    co.eliminate_zeros()
    rows, cols = [], []
    for u in range(nu):
        nb = FR[u].indices if FR[u].nnz else co[u].indices
        if len(nb) > cp["hop_k"]:
            nb = rng.choice(nb, cp["hop_k"], replace=False)
        rows += [u] * len(nb)
        cols += list(nb)
    ops["hop"] = binary_csr(np.array(rows, dtype=np.int64), np.array(cols, dtype=np.int64), (nu, nu))
    # SNAPS: the knn_k most similar users (cosine of the SVD features), similarity weights
    U, S, _ = svds(UA, k=cp["svd_dim"])
    x = U * np.sqrt(S)
    x = x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)
    sim = x @ x.T
    np.fill_diagonal(sim, -np.inf)
    kk = cp["knn_k"]
    idx = np.argpartition(-sim, kk, axis=1)[:, :kk]
    v = np.clip(np.take_along_axis(sim, idx, 1), 0, None)
    ops["sim"] = sp.csr_matrix((v.ravel(), (np.repeat(np.arange(nu), kk), idx.ravel())), shape=(nu, nu))
    return {name: Operator(name, W) for name, W in ops.items()}


class PairRules:
    """The operators of a split, their evi on the validation pairs and the ones kept."""

    def __init__(self, cfg: dict[str, Any], s) -> None:
        self.split = s
        self.all_operators = build_operators(cfg, s, np.random.default_rng(s.seed))
        xu, xa = s.val_pairs.numpy()
        xy = s.val_y.numpy()
        self.evi: dict[str, float] = {}
        for name, op in self.all_operators.items():
            row, yu, ya, w, _ = op.neighbours(xu, xa)
            link = s.is_known(yu, ya) & ~((yu == xu[row]) & (ya == xa[row]))
            mass = np.bincount(row, weights=w * link, minlength=len(xu))
            self.evi[name] = float((mass * xy).sum() / mass.sum()) if mass.sum() > 0 else 0.0
        self.operators = [op for n, op in self.all_operators.items()
                          if op.component != "rule" or self.evi[n] >= cfg["rules"]["min_evi"]]
        self.kept = [op.name for op in self.operators if op.component == "rule"]


def aps(p_link: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
    """Randomised APS of the classes (no_link, link): mass of the class ranked above + u * own probability."""
    p = torch.stack([1 - p_link, p_link], dim=1)
    top = p.argmax(1, keepdim=True)
    above = torch.where(torch.arange(2)[None, :] == top, torch.zeros_like(p), p.gather(1, top))
    return above + torch.rand(p.shape, generator=gen, dtype=p.dtype) * p


def pair_scores(s, emb, u: np.ndarray, a: np.ndarray, gen: torch.Generator) -> torch.Tensor:
    """Scores (n, 2) of the pairs (u, a): the label of the known links, APS otherwise."""
    zu, za = emb
    p = torch.sigmoid((zu[torch.as_tensor(u)].double() * za[torch.as_tensor(a)].double()).sum(1))
    sc = aps(p, gen)
    sc[torch.as_tensor(s.is_known(u, a))] = torch.tensor([1.0, 0.0], dtype=sc.dtype)
    return sc


def diffusing_terms(R: PairRules, emb, u: np.ndarray, a: np.ndarray, gen: torch.Generator) -> dict:
    """For every operator kept: DT (n, 2) and whether it pairs X with something."""
    out = {}
    for op in R.operators:
        row, yu, ya, w, linked = op.neighbours(u, a)
        sy = pair_scores(R.split, emb, yu, ya, gen)
        dt = torch.stack([torch.as_tensor(np.bincount(row, weights=w * sy[:, c].numpy(), minlength=len(u)))
                          for c in range(2)], dim=1)
        out[op.name] = (dt, torch.as_tensor(linked))
    return out


def evidence(R: PairRules, sc: torch.Tensor, dts: dict, components: tuple[str, ...], weighting: str
             ) -> list[torch.Tensor]:
    """The evidence matrices of the components; the rules diffuse the link column only."""
    if not components:
        return []
    ops = [o for o in R.operators if o.component in components]
    classes = lambda o: [LINK] if o.component == "rule" else [0, 1]
    if weighting == "tuned":
        out = []
        for c in components:
            total, count = torch.zeros_like(sc), torch.zeros(2, dtype=sc.dtype)
            for o in (o for o in ops if o.component == c):
                dt, on = dts[o.name]
                for k in classes(o):
                    total[:, k] += torch.where(on, dt[:, k], sc[:, k])
                    count[k] += 1
            out.append(torch.where(count > 0, total / count.clamp_min(1), sc))
        return out
    total, weight = torch.zeros_like(sc), torch.zeros_like(sc)
    for o in ops:
        dt, on = dts[o.name]
        for k in classes(o):
            total[:, k] += R.evi[o.name] * on * dt[:, k]
            weight[:, k] += R.evi[o.name] * on
    return [torch.where(weight > 0, total / weight.clamp_min(1e-12), sc)]


def default_weights(cp: dict[str, Any], components: tuple[str, ...], weighting: str) -> tuple[float, ...]:
    if not components:
        return ()
    if weighting == "evi" or len(components) == 1:
        return (cp["daps_lambda"] if components == ("hom",) and weighting == "tuned" else cp["rule_lambda"],)
    return (1 / (len(components) + 1),) * len(components)


def grid(cp: dict[str, Any], n: int) -> list[tuple[float, ...]]:
    step = cp["lambda_step"]
    if n == 1:
        return [(float(v),) for v in np.round(np.arange(step, 1 - 1e-9, step), 6)]
    return weight_grid(step, n)


def combine(sc: torch.Tensor, ev: list[torch.Tensor], w: tuple[float, ...]) -> torch.Tensor:
    out = (1 - sum(w)) * sc
    for wi, e in zip(w, ev):
        out = out + wi * e
    return out


def conformal(cp: dict[str, Any], sc: torch.Tensor, ev: list[torch.Tensor], y: torch.Tensor,
              components: tuple[str, ...], weighting: str, tuned: bool, coverage: float, seed: int
              ) -> dict[str, Any]:
    """Split CP on the test pairs; weights fixed or tuned on max_tune pairs."""
    gen = torch.Generator().manual_seed(seed)
    perm = torch.randperm(len(y), generator=gen)
    w = default_weights(cp, components, weighting)
    if tuned:
        tu, perm = perm[:cp["max_tune"]], perm[cp["max_tune"]:]
        s_t, ev_t, y_t = sc[tu], [e[tu] for e in ev], y[tu]

        def size_hit(weights):
            sh = combine(s_t, ev_t, weights)
            m = set_metrics(sh <= threshold(sh[torch.arange(len(y_t)), y_t], coverage), y_t)
            return m["set_size"], m["singleton_hit"]

        zero = (0.0,) * len(w)
        size0, hit0 = size_hit(zero)
        hit0 = max(hit0, 1 / len(y_t))

        def objective(weights):
            size, hit = size_hit(weights)
            return size / size0 - cp["w_singleton"] * hit / hit0

        w = min([zero] + grid(cp, len(w)), key=objective)
    sh, yy = combine(sc[perm], [e[perm] for e in ev], w), y[perm]
    true = sh[torch.arange(len(yy)), yy]
    n_cal = min(cp["max_calib"], len(yy) // 2)
    rows = []
    for _ in range(cp["n_iters"]):
        p = torch.randperm(len(yy), generator=gen)
        cal, ev_i = p[:n_cal], p[n_cal:]
        rows.append(set_metrics(sh[ev_i] <= threshold(true[cal], coverage), yy[ev_i]))
    out: dict[str, Any] = {}
    for key in rows[0]:
        values = [r[key] for r in rows]
        out[key], out[f"{key}_std"] = float(np.mean(values)), float(np.std(values))
    out["weights"] = " ".join(f"{x:g}" for x in w)
    return out
