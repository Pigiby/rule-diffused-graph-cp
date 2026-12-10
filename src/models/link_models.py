"""Link predictors user -> artist on Last.fm (GCN, GAT, HAN, MAGNN), trained as in MAGNN.

Every model is an encoder (an embedding z for every user and artist) with a dot-product decoder: the score of (u, a)
is z_u . z_a, p(link) = sigmoid of it. Training (fit): full batch, Adam, binary cross-entropy; every epoch a share
"supervision" of the observed interactions are the positives and are hidden from the encoder (as MAGNN masks the
target link in its instances), as many uniform random negatives; early stopping on the validation AUC.
"""
from __future__ import annotations

import copy
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv, GCNConv
from torch_geometric.utils import softmax

from models.magnn import complex_mul, sample_instances

# the metapaths of MAGNN on Last.fm: user side and artist side
METAPATHS = {"user": [["user", "user"], ["user", "artist", "user"], ["user", "artist", "tag", "artist", "user"]],
             "artist": [["artist", "user", "artist"], ["artist", "tag", "artist"],
                        ["artist", "user", "user", "artist"]]}


def dot(zu: torch.Tensor, za: torch.Tensor, pairs: torch.Tensor) -> torch.Tensor:
    return (zu[pairs[0]] * za[pairs[1]]).sum(1)


def roc_auc(score: torch.Tensor, y: torch.Tensor) -> float:
    """Probability that a positive scores above a negative (ties count 1/2)."""
    order = torch.argsort(score)
    s, yy = score[order], y[order].double()
    _, inv, counts = torch.unique(s, return_inverse=True, return_counts=True)
    first = torch.cumsum(counts, 0) - counts
    ranks = (first[inv] + (counts[inv] - 1) / 2.0 + 1).double()
    n_pos, n_neg = yy.sum(), len(yy) - yy.sum()
    return float((ranks[yy == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def average_precision(score: torch.Tensor, y: torch.Tensor) -> float:
    yy = y[torch.argsort(score, descending=True)].double()
    precision = torch.cumsum(yy, 0) / torch.arange(1, len(yy) + 1)
    return float((precision * yy).sum() / yy.sum())


def fit(name: str, s, m: dict[str, Any], device: torch.device) -> tuple[tuple[torch.Tensor, torch.Tensor],
                                                                         dict[str, float]]:
    """Train model `name` (config m) on the split s; the embeddings (users, artists) on the CPU and the test
    AUC / AP of the model."""
    torch.manual_seed(s.seed)
    rng = np.random.default_rng(s.seed)
    net = NETWORKS[name](s, m, rng, device).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=m["lr"], weight_decay=m.get("weight_decay", 0.0))
    observed = torch.as_tensor(s.observed, device=device)
    n_obs = observed.shape[1]
    n_sup = int(round(m["supervision"] * n_obs))
    val_pairs = s.val_pairs.to(device)
    best, best_state, wait = -1.0, copy.deepcopy(net.state_dict()), 0
    for _ in range(m["max_epochs"]):
        net.train()
        opt.zero_grad()
        sup = torch.as_tensor(rng.permutation(n_obs)[:n_sup], device=device)
        visible = torch.ones(n_obs, dtype=torch.bool, device=device)
        visible[sup] = False                                       # the supervision edges are hidden this epoch
        neg = torch.as_tensor(s.sample_negatives(n_sup, rng), device=device)
        zu, za = net(visible)
        score = torch.cat([dot(zu, za, observed[:, sup]), dot(zu, za, neg)])
        target = torch.cat([torch.ones(n_sup), torch.zeros(n_sup)]).to(device)
        F.binary_cross_entropy_with_logits(score, target).backward()
        opt.step()
        net.eval()
        with torch.no_grad():
            zu, za = net()
            auc = roc_auc(dot(zu, za, val_pairs).cpu(), s.val_y)
        if auc > best:
            best, best_state, wait = auc, copy.deepcopy(net.state_dict()), 0
        else:
            wait += 1
            if wait >= m["patience"]:
                break
    net.load_state_dict(best_state)
    net.eval()
    with torch.no_grad():
        zu, za = net()
    zu, za = zu.cpu(), za.cpu()
    score = dot(zu, za, s.test_pairs)
    return (zu, za), {"auc": roc_auc(score, s.test_y), "ap": average_precision(score, s.test_y)}


# ---------------------------------------------------------------------------------------------- GCN, GAT

class Homogeneous(nn.Module):
    """Users, artists and tags as one graph: the edges user-artist (observed), user-user, artist-tag in both
    directions; the input of a node is a learned embedding; two convolutions."""

    def __init__(self, s, conv1: nn.Module, conv2: nn.Module, dim: int, dropout: float) -> None:
        super().__init__()
        nu, na, nt = s.n_users, s.n_artists, s.num_nodes["tag"]
        self.nu, self.na = nu, na
        u, a = s.observed[0], s.observed[1] + nu
        ids = np.arange(s.observed.shape[1])
        tu, tt = s.tags[0] + nu, s.tags[1] + nu + na
        src = np.concatenate([u, a, s.friends[0], tu, tt])
        dst = np.concatenate([a, u, s.friends[1], tt, tu])
        eid = np.concatenate([ids, ids, np.full(s.friends.shape[1] + 2 * len(tu), -1)])   # observed interaction
        self.register_buffer("edges", torch.as_tensor(np.vstack([src, dst]), dtype=torch.long))
        self.register_buffer("edge_ids", torch.as_tensor(eid, dtype=torch.long))
        self.embed = nn.Embedding(nu + na + nt, dim)
        nn.init.xavier_normal_(self.embed.weight)
        self.conv1, self.conv2, self.dropout = conv1, conv2, dropout

    def forward(self, visible: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        e = self.edges
        if visible is not None:
            e = e[:, (self.edge_ids < 0) | visible[self.edge_ids.clamp_min(0)]]
        h = F.dropout(self.embed.weight, self.dropout, self.training)
        h = F.dropout(F.elu(self.conv1(h, e)), self.dropout, self.training)
        h = self.conv2(h, e)
        return h[:self.nu], h[self.nu:self.nu + self.na]


def gcn(s, m, rng, device) -> nn.Module:
    h = m["hidden"]
    return Homogeneous(s, GCNConv(h, h), GCNConv(h, h), h, m["dropout"])


def gat(s, m, rng, device) -> nn.Module:
    h, k = m["hidden"], m["heads"]
    return Homogeneous(s, GATConv(h * k, h, heads=k, dropout=m["dropout"]),
                       GATConv(h * k, h * k, heads=1, dropout=m["dropout"]), h * k, m["dropout"])


# ---------------------------------------------------------------------------------------------- HAN, MAGNN

def instances(s, rng: np.random.Generator, n_walks: int) -> dict[str, list]:
    """Per target type: (types, metapath instances (E, len), the observed interactions every instance uses
    (E, steps), -1 for none)."""
    na = s.n_artists
    keys = s.observed[0].astype(np.int64) * na + s.observed[1]
    order = np.argsort(keys)
    out = {}
    for target, paths in METAPATHS.items():
        out[target] = []
        for types in paths:
            inst = sample_instances(s.adjacency, types, s.num_nodes[target], n_walks, rng)
            used = []
            for i, (a, b) in enumerate(zip(types, types[1:])):
                if {a, b} == {"user", "artist"}:
                    u, art = (inst[:, i], inst[:, i + 1]) if a == "user" else (inst[:, i + 1], inst[:, i])
                    used.append(order[np.searchsorted(keys, u * na + art, sorter=order)])
            used = np.stack(used, 1) if used else np.full((len(inst), 1), -1)
            out[target].append((types, torch.as_tensor(inst), torch.as_tensor(used)))
    return out


def visible_instances(used: torch.Tensor, visible: torch.Tensor | None) -> torch.Tensor:
    """The instances whose observed interactions are all visible."""
    if visible is None:
        return torch.ones(len(used), dtype=torch.bool, device=used.device)
    return ((used < 0) | visible[used.clamp_min(0)]).all(1)


class HAN(nn.Module):
    """HAN (Wang et al., 2019) for users and artists: one GATConv per metapath graph (the two ends of the sampled
    instances), semantic attention; learned node embeddings."""

    def __init__(self, s, m, rng, device) -> None:
        super().__init__()
        inst = instances(s, rng, m["max_instances"])
        self.graphs = {t: [(torch.stack([i[:, -1], i[:, 0]]).to(device), used.to(device)) for _, i, used in v]
                       for t, v in inst.items()}
        h, k, d = m["hidden"], m["heads"], m["hidden"] * m["heads"]
        self.dropout = m["dropout"]
        self.embed = nn.ModuleDict({t: nn.Embedding(s.num_nodes[t], d) for t in inst})
        for e in self.embed.values():
            nn.init.xavier_normal_(e.weight)
        self.convs = nn.ModuleDict({t: nn.ModuleList(GATConv(d, h, heads=k, dropout=self.dropout) for _ in v)
                                    for t, v in inst.items()})
        self.project = nn.ModuleDict({t: nn.Linear(d, m["semantic_hidden"]) for t in inst})
        self.q = nn.ModuleDict({t: nn.Linear(m["semantic_hidden"], 1, bias=False) for t in inst})
        self.out = nn.ModuleDict({t: nn.Linear(d, d) for t in inst})

    def encode(self, t: str, visible: torch.Tensor | None) -> torch.Tensor:
        x = F.dropout(self.embed[t].weight, self.dropout, self.training)
        z = torch.stack([F.elu(conv(x, e[:, visible_instances(used, visible)]))
                         for conv, (e, used) in zip(self.convs[t], self.graphs[t])], dim=1)
        beta = torch.softmax(self.q[t](torch.tanh(self.project[t](z))).mean(0), dim=0)
        return self.out[t](F.dropout((beta.unsqueeze(0) * z).sum(1), self.dropout, self.training))

    def forward(self, visible: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        return self.encode("user", visible), self.encode("artist", visible)


class MAGNN(nn.Module):
    """MAGNN (Fu et al., 2020) for users and artists: rotation (RotatE0) instance encoder, intra-metapath attention
    over the sampled instances of a node, inter-metapath attention; learned embeddings for users, artists, tags."""

    def __init__(self, s, m, rng, device) -> None:
        super().__init__()
        self.num_nodes = s.num_nodes
        self.inst = {t: [(types, i.to(device), used.to(device)) for types, i, used in v]
                     for t, v in instances(s, rng, m["max_instances"]).items()}
        h, k = m["hidden"], m["heads"]
        if h % 2:
            raise ValueError("MAGNN rotation encoder needs an even hidden size")
        self.hidden, self.heads, self.dropout = h, k, m["dropout"]
        self.embed = nn.ModuleDict({t: nn.Embedding(n, h) for t, n in s.num_nodes.items()})
        for e in self.embed.values():
            nn.init.xavier_normal_(e.weight)
        pairs = sorted({tuple(sorted(p)) for v in self.inst.values() for types, _, _ in v
                        for p in zip(types, types[1:])})
        self.relation = {p: i for i, p in enumerate(pairs)}
        self.r = nn.Parameter(torch.randn(len(pairs), h // 2, 2) * 0.1)
        self.a1 = nn.ModuleDict({t: nn.ModuleList(nn.Linear(h, k, bias=False) for _ in v)
                                 for t, v in self.inst.items()})
        self.a2 = nn.ModuleDict({t: nn.ParameterList(nn.Parameter(torch.randn(1, k, h) * 0.1) for _ in v)
                                 for t, v in self.inst.items()})
        self.semantic = nn.ModuleDict({t: nn.Linear(k * h, m["semantic_hidden"]) for t in self.inst})
        self.q = nn.ModuleDict({t: nn.Linear(m["semantic_hidden"], 1, bias=False) for t in self.inst})
        self.out = nn.ModuleDict({t: nn.Linear(k * h, h) for t in self.inst})

    def rotations(self, types: list[str]) -> list[torch.Tensor]:
        r = F.normalize(self.r, p=2, dim=2)
        rot = [torch.stack([torch.ones_like(r[0, :, 0]), torch.zeros_like(r[0, :, 0])], dim=1)]
        for a, b in zip(types, types[1:]):
            rel = r[self.relation[tuple(sorted((a, b)))]]
            if (a, b) != tuple(sorted((a, b))):
                rel = rel * torch.tensor([1.0, -1.0], device=rel.device)
            rot.append(complex_mul(rot[-1], rel))
        return rot

    def encode(self, target: str, h: dict[str, torch.Tensor], visible: torch.Tensor | None) -> torch.Tensor:
        n, z = self.num_nodes[target], []
        for p, (types, inst, used) in enumerate(self.inst[target]):
            inst = inst[visible_instances(used, visible)]
            rot = self.rotations(types)
            enc = sum(complex_mul(h[t][inst[:, i]].view(-1, self.hidden // 2, 2), rot[i])
                      for i, t in enumerate(types)).view(-1, self.hidden) / len(types)
            v = inst[:, 0]
            e = F.leaky_relu(self.a1[target][p](h[target])[v] + (enc.unsqueeze(1) * self.a2[target][p]).sum(-1), 0.01)
            alpha = F.dropout(softmax(e, v, num_nodes=n), self.dropout, self.training)
            out = torch.zeros(n, self.heads, self.hidden, device=enc.device)
            out.index_add_(0, v, alpha.unsqueeze(-1) * enc.unsqueeze(1))
            z.append(F.elu(out).reshape(n, -1))
        z = torch.stack(z, dim=1)
        beta = torch.softmax(self.q[target](torch.tanh(self.semantic[target](z))).mean(0), dim=0)
        return self.out[target](F.dropout((beta.unsqueeze(0) * z).sum(1), self.dropout, self.training))

    def forward(self, visible: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        h = {t: F.dropout(e.weight, self.dropout, self.training) for t, e in self.embed.items()}
        return self.encode("user", h, visible), self.encode("artist", h, visible)


NETWORKS = {"GCN": gcn, "GAT": gat, "HAN": HAN, "MAGNN": MAGNN}
