from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from conformal.rule import RuleParser, rule_probabilities
from conformal.score_manager import ScoreManager, Weights, weight_grid
from graphs.graph import hop_neighbours

HOM, SIM, RULES = "hom", "sim", "rule"


@dataclass
class Link:
    """One rule  psi(X,Y) -> (body(Y) <-> head(X)), read as an operator: the score of head at v gets the mean of
    the scores of body over the nodes u that psi pairs with v (A row v: weights summing to 1, or 0 if none)."""
    text: str
    component: str           # HOM, SIM or RULES
    head: int
    body: int
    A: torch.Tensor          # sparse (n, n), rows sum to 1 or 0
    linked: torch.Tensor     # (n,) bool: psi pairs v with at least one node
    pairs: torch.Tensor      # (2, m) the pairs (v, u) of psi, for evi


class Evidence:
    """The rules of one dataset, built once and shared by every scorer.

    HOM  rho_hom^k: hop(X,Y) -> (k(Y) <-> k(X)), one per class. hop(v, .) = at most k = cfg["cp"]["hop_k"]
         classified nodes at the smallest hop distance from v in data.full_graph() (graphs.hop_neighbours; drawn
         at random if there are more). Mean over them.
    SIM  rho_sim^k: sim_M(X,Y) -> (k(Y) <-> k(X)), one per class: the M = cfg["cp"]["knn_k"] nodes most similar to
         v (cosine on the features), similarity-weighted mean as in SNAPS.
    RULES the rules of data.rules (has_label(X,a) <= R(X,Y), has_label(Y,b)): mean over the nodes R links to v.
    """

    def __init__(self, cfg: dict[str, Any], data) -> None:
        self.data = data
        cp = cfg["cp"]
        n, K = data.n, len(data.classes)
        adj, target = data.full_graph()
        hop = torch.as_tensor(hop_neighbours(adj, target, cp["hop_k"], cfg["graph"]["seed"]))
        A_hop, linked_hop = mean_operator(hop, n)
        knn, knn_pairs = knn_operator(data.x, cp["knn_k"])
        self.links: dict[str, list[Link]] = {
            HOM: [Link(f"hop(X,Y) -> (k{c}(Y) <-> k{c}(X))", HOM, c, c, A_hop, linked_hop, hop) for c in range(K)],
            SIM: [Link(f"sim(X,Y) -> (k{c}(Y) <-> k{c}(X))", SIM, c, c, knn, torch.ones(n, dtype=torch.bool),
                       knn_pairs) for c in range(K)],
            RULES: []}
        parser = RuleParser(data.classes, list(data.relations))
        operators: dict[tuple[str, str], tuple] = {}
        for r in parser.read(data.rules):
            key = (r.relation, r.direction)
            if key not in operators:
                edges = data.relations[r.relation]
                pairs = edges if r.direction == "successors" else edges.flip(0)
                operators[key] = (*mean_operator(pairs, n), pairs)
            A, linked, pairs = operators[key]
            self.links[RULES].append(Link(r.text, RULES, r.head_class, r.body_class, A, linked, pairs))
        self.hop_pairs = hop
        self.evi_cache: dict[bytes, dict[str, float]] = {}

    def evi(self, labelled: torch.Tensor) -> dict[str, float]:
        """evi(rho->) = P(head(x) | psi(x,u), body(u)) of every rule on the pairs of labelled nodes (0 if none)."""
        key = np.sort(labelled.numpy()).tobytes()
        if key not in self.evi_cache:
            mask = torch.zeros(self.data.n, dtype=torch.bool)
            mask[labelled] = True
            out = {}
            for link in (l for ls in self.links.values() for l in ls):
                p = rule_probabilities(link.head, link.body, link.pairs, self.data.y, mask)[0]
                out[link.text] = 0.0 if math.isnan(p) else p
            self.evi_cache[key] = out
        return self.evi_cache[key]


class Diffusion(ScoreManager):
    """Base score diffused along the rules of some components (eq. 9 of the paper).

    weighting "tuned": one weight per component,  s_hat = (1 - sum_c w_c) s + sum_c w_c E_c,  E_c(v, a) = mean over
        the rules of c with head a of their diffusing term (s(v, a) for a rule that links v to no node, and
        E_c = s for a class that heads no rule of c). Fixed weights: cfg daps_lambda / rule_lambda for one
        component, 1 / (n_components + 1) each otherwise; tuned on the grid of step lambda_step.
    weighting "evi": s_hat = (1 - beta) s + beta sum_rho beta_rho DT_rho, over the rules of every component
        with head a that link v to some node, beta_rho = evi(rho->) / sum (on the labelled nodes of the split);
        s_hat = s if no rule with positive evi links v. beta fixed (rule_lambda) or tuned.

    DAPS = (HOM,), SNAPS = (HOM, SIM), RULE = (RULES,), RULE+H = (RULES, HOM), RULE+S = (RULES, SIM),
    RULE+H+S = (RULES, HOM, SIM).
    """

    NAMES = {(HOM,): "DAPS", (HOM, SIM): "SNAPS", (RULES,): "RULE", (RULES, HOM): "RULE+H", (RULES, SIM): "RULE+S",
             (RULES, HOM, SIM): "RULE+H+S"}

    def __init__(self, cfg: dict[str, Any], data, evidence: Evidence, components: tuple[str, ...],
                 weighting: str = "tuned", use_labels: bool = False) -> None:
        super().__init__(cfg, data, use_labels)
        if weighting not in ("tuned", "evi"):
            raise ValueError(f"weighting must be 'tuned' or 'evi', not {weighting!r}")
        self.evidence_links, self.components, self.weighting = evidence, components, weighting
        self.method = self.NAMES[components] + ("-evi" if weighting == "evi" else "")
        if weighting == "evi" or len(components) == 1:
            first = "daps_lambda" if components == (HOM,) and weighting == "tuned" else "rule_lambda"
            self.default_weights = (self.cfg[first],)
        else:
            self.default_weights = (1 / (len(components) + 1),) * len(components)
        self.rule_weights: dict[str, float] = {}

    def scores(self, logits: torch.Tensor, labelled: torch.Tensor, gen: torch.Generator
               ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        if self.weighting == "evi":
            self.rule_weights = self.evidence_links.evi(labelled)
        return super().scores(logits, labelled, gen)

    def evidence(self, s: torch.Tensor) -> list[torch.Tensor]:
        links = self.evidence_links.links
        if self.weighting == "tuned":
            return [component_mean(s, links[c]) for c in self.components]
        total, weight = torch.zeros_like(s), torch.zeros_like(s)
        for c in self.components:
            for link in links[c]:
                w = self.rule_weights.get(link.text, 0.0)
                if w <= 0:
                    continue
                on = link.linked.to(s.dtype)
                total[:, link.head] += w * on * torch.sparse.mm(link.A, s[:, [link.body]]).squeeze(1)
                weight[:, link.head] += w * on
        return [torch.where(weight > 0, total / weight.clamp_min(1e-12), s)]

    def grid(self) -> list[Weights]:
        step = self.cfg["lambda_step"]
        if len(self.default_weights) == 1:
            return [(float(lam),) for lam in np.round(np.arange(step, 1 - 1e-9, step), 6)]
        return weight_grid(step, len(self.default_weights))

    def weight_table(self, labelled: torch.Tensor) -> list[tuple[str, float]]:
        """The evi(rho->) of the rules of the components (for the log)."""
        evi = self.evidence_links.evi(labelled)
        return [(l.text, evi[l.text]) for c in self.components for l in self.evidence_links.links[c]]


def component_mean(s: torch.Tensor, links: list[Link]) -> torch.Tensor:
    """E(v, a) = mean over the links with head a of (their diffusing term if they link v, s(v, a) otherwise);
    s(v, a) for the classes that head no link."""
    total, count = torch.zeros_like(s), torch.zeros(s.shape[1], dtype=s.dtype)
    for link in links:
        dt = torch.sparse.mm(link.A, s[:, [link.body]]).squeeze(1)
        total[:, link.head] += torch.where(link.linked, dt, s[:, link.head])
        count[link.head] += 1
    return torch.where(count > 0, total / count.clamp_min(1), s)


def mean_operator(pairs: torch.Tensor, n: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Sparse (n, n) with row v = 1 / |{u}| on the distinct u of the pairs (v, u), and whether v has any."""
    A = torch.sparse_coo_tensor(pairs, torch.ones(pairs.shape[1], dtype=torch.float64), (n, n)).coalesce()
    idx = A.indices()
    degree = torch.bincount(idx[0], minlength=n).to(torch.float64)
    A = torch.sparse_coo_tensor(idx, 1 / degree[idx[0]], (n, n)).coalesce()
    return A, degree > 0


def knn_operator(x: torch.Tensor, k: int, chunk: int = 2048) -> tuple[torch.Tensor, torch.Tensor]:
    """Sparse (n, n): row v = the k most similar nodes to v (cosine, v excluded), weights = similarity / sum;
    and the pairs (v, u)."""
    xn = x.double() / x.double().norm(dim=1, keepdim=True).clamp_min(1e-12)
    n = len(x)
    vals, cols = [], []
    for start in range(0, n, chunk):
        sim = xn[start:start + chunk] @ xn.T
        rows = torch.arange(len(sim))
        sim[rows, rows + start] = -math.inf                          # not itself
        v, c = sim.topk(k, dim=1)
        vals.append(v)
        cols.append(c)
    v, c = torch.cat(vals).clamp_min(0), torch.cat(cols)
    v = v / v.sum(1, keepdim=True).clamp_min(1e-12)
    rows = torch.arange(n).repeat_interleave(k)
    pairs = torch.stack([rows, c.reshape(-1)])
    return torch.sparse_coo_tensor(pairs, v.reshape(-1), (n, n)).coalesce(), pairs


# the diffused scores of the experiments: (components, weighting)
EXPERIMENTS = [((HOM,), "tuned"),
               ((HOM, SIM), "tuned"), ((HOM, SIM), "evi"),
               ((RULES,), "tuned"), ((RULES,), "evi"),
               ((RULES, HOM), "tuned"), ((RULES, HOM), "evi"),
               ((RULES, SIM), "tuned"), ((RULES, SIM), "evi"),
               ((RULES, HOM, SIM), "tuned"), ((RULES, HOM, SIM), "evi")]


def cp_methods(cfg: dict[str, Any], data) -> list:
    """The CP methods of an experiment: the standard score, then every diffused score of EXPERIMENTS without and
    with +L, its weights fixed and tuned (for "evi": beta fixed and tuned)."""
    from conformal.conformal_manager import ConformalManager
    evidence = Evidence(cfg, data)
    methods = [ConformalManager(cfg, ScoreManager(cfg, data))]
    for components, weighting in EXPERIMENTS:
        for use_labels in (False, True):
            scorer = Diffusion(cfg, data, evidence, components, weighting, use_labels)
            methods += [ConformalManager(cfg, scorer, tuned=tuned) for tuned in (False, True)]
    return methods
