from __future__ import annotations

from typing import Any

import numpy as np
import scipy.sparse as sp
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.utils import softmax

from models.model_manager import ModelManager


class MAGNN(ModelManager):
    """MAGNN (Fu et al., WWW 2020) for node classification on the target type, one layer as MAGNN_nc_mb.

    For every metapath P of data.spec["metapaths"] (e.g. APTPA) the instances ending in a target node v
    (v = n_0, n_1, ..., n_L) are sampled once: model_cfg["max_instances"] random walks from v that follow the node
    types of P, duplicates removed (every instance if there are fewer). Every node type gets a linear projection of
    its features to `hidden` (a learned embedding if it has none), then
      intra-metapath  instance encoder "rotation" (RotatE0): h_P(v, u) = mean_i rot_i * h(n_i), with rot_0 = 1 and
                      rot_i = rot_{i-1} * r_{type(n_{i-1}) type(n_i)} (complex, unit modulus; r_ba = conj(r_ab));
                      `heads` attention heads over the instances of v:  e = LeakyReLU(a1 h(v) + a2 h_P(v, u)),
                      h_v^P = ELU(sum softmax(e) h_P(v, u)), heads concatenated
      inter-metapath  beta_P = softmax_P(q^T mean_v tanh(M h_v^P + b)) (dimension semantic_hidden),
                      h_v = sum_P beta_P h_v^P
      output          linear -> logits."""

    name = "MAGNN"

    def __init__(self, cfg: dict[str, Any], data) -> None:
        super().__init__(cfg, data)
        h = data.hetero
        self.types = list(h["num_nodes"])
        self.x = {t: x.to(self.device) for t, x in h["x"].items() if t != data.target}
        rng = np.random.default_rng(cfg["graph"]["seed"])
        adjacency = type_adjacency(h)
        self.metapaths = []
        for name, types in data.spec["metapaths"].items():
            inst = sample_instances(adjacency, types, h["num_nodes"][data.target], self.model_cfg["max_instances"],
                                    rng)
            self.metapaths.append((types, torch.as_tensor(inst, device=self.device)))

    def build_network(self, graph=None) -> nn.Module:
        m = self.model_cfg
        return MAGNNNetwork(self.data, self.x, self.metapaths, m["hidden"], m["heads"], m["semantic_hidden"],
                            m["dropout"], m.get("attn_dropout", m["dropout"]))


class MAGNNNetwork(nn.Module):

    def __init__(self, data, x: dict[str, torch.Tensor], metapaths: list[tuple[list[str], torch.Tensor]],
                 hidden: int, heads: int, semantic_hidden: int, dropout: float, attn_dropout: float) -> None:
        super().__init__()
        if hidden % 2:
            raise ValueError("MAGNN rotation encoder needs an even hidden size")
        self.target, self.x, self.metapaths = data.target, x, metapaths
        self.hidden, self.heads, self.dropout, self.attn_dropout = hidden, heads, dropout, attn_dropout
        num_nodes = data.hetero["num_nodes"]
        in_dim = {t: v.shape[1] for t, v in x.items()}
        in_dim[data.target] = data.x.shape[1]
        self.project = nn.ModuleDict({t: nn.Linear(d, hidden) for t, d in in_dim.items()})
        self.embed = nn.ModuleDict({t: nn.Embedding(n, hidden) for t, n in num_nodes.items() if t not in in_dim})
        for lin in self.project.values():
            nn.init.xavier_normal_(lin.weight, gain=1.414)
        pairs = sorted({tuple(sorted(p)) for types, _ in metapaths for p in zip(types, types[1:])})
        self.relation = {p: i for i, p in enumerate(pairs)}
        self.r = nn.Parameter(torch.randn(len(pairs), hidden // 2, 2) * 0.1)
        self.a1 = nn.ModuleList(nn.Linear(hidden, heads, bias=False) for _ in metapaths)
        self.a2 = nn.ParameterList(nn.Parameter(torch.randn(1, heads, hidden) * 0.1) for _ in metapaths)
        self.semantic = nn.Linear(heads * hidden, semantic_hidden)
        self.q = nn.Linear(semantic_hidden, 1, bias=False)
        self.classify = nn.Linear(heads * hidden, len(data.classes))

    def rotations(self, types: list[str]) -> list[torch.Tensor]:
        """rot_i (hidden / 2, 2) for every position of the metapath."""
        r = F.normalize(self.r, p=2, dim=2)
        rot = [torch.stack([torch.ones_like(r[0, :, 0]), torch.zeros_like(r[0, :, 0])], dim=1)]
        for a, b in zip(types, types[1:]):
            rel = r[self.relation[tuple(sorted((a, b)))]]
            if (a, b) != tuple(sorted((a, b))):
                rel = rel * torch.tensor([1.0, -1.0], device=rel.device)              # conjugate
            rot.append(complex_mul(rot[-1], rel))
        return rot

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = {}
        for t, lin in self.project.items():
            h[t] = lin(x if t == self.target else self.x[t])
        for t, emb in self.embed.items():
            h[t] = emb.weight
        h = {t: F.dropout(v, p=self.dropout, training=self.training) for t, v in h.items()}
        n = h[self.target].shape[0]

        z = []
        for p, (types, inst) in enumerate(self.metapaths):
            rot = self.rotations(types)
            enc = sum(complex_mul(h[t][inst[:, i]].view(-1, self.hidden // 2, 2), rot[i])
                      for i, t in enumerate(types)).view(-1, self.hidden) / len(types)          # (E, hidden)
            v = inst[:, 0]
            e = F.leaky_relu(self.a1[p](h[self.target])[v] + (enc.unsqueeze(1) * self.a2[p]).sum(-1), 0.01)
            alpha = softmax(e, v, num_nodes=n)                                                    # (E, heads)
            alpha = F.dropout(alpha, p=self.attn_dropout, training=self.training)
            out = torch.zeros(n, self.heads, self.hidden, device=enc.device, dtype=enc.dtype)
            out.index_add_(0, v, alpha.unsqueeze(-1) * enc.unsqueeze(1))
            z.append(F.elu(out).reshape(n, -1))
        z = torch.stack(z, dim=1)                                                                 # (n, P, d)
        w = self.q(torch.tanh(self.semantic(z))).mean(dim=0)                                      # (P, 1)
        beta = torch.softmax(w, dim=0)
        out = (beta.unsqueeze(0) * z).sum(dim=1)
        return self.classify(F.dropout(out, p=self.dropout, training=self.training))


def complex_mul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """(..., 2) x (..., 2) as complex numbers (real, imaginary)."""
    re = a[..., 0] * b[..., 0] - a[..., 1] * b[..., 1]
    im = a[..., 0] * b[..., 1] + a[..., 1] * b[..., 0]
    return torch.stack([re, im], dim=-1)


def type_adjacency(hetero: dict) -> dict[tuple[str, str], sp.csr_matrix]:
    """Binary (|a|, |b|) adjacency for every pair of node types linked by some edge type (both directions)."""
    n = hetero["num_nodes"]
    out: dict[tuple[str, str], sp.csr_matrix] = {}
    for (a, _, b), e in hetero["edges"].items():
        src, dst = e.numpy()
        for (s, t, i, j) in ((a, b, src, dst), (b, a, dst, src)):
            M = sp.csr_matrix((np.ones(len(i)), (i, j)), shape=(n[s], n[t]))
            out[(s, t)] = M if (s, t) not in out else out[(s, t)] + M
    for M in out.values():
        M.data[:] = 1.0
    return out


def sample_instances(adjacency: dict, types: list[str], n_target: int, n_walks: int, rng: np.random.Generator
                     ) -> np.ndarray:
    """(E, len(types)) metapath instances (v = column 0, ..., u): n_walks random walks from every target node
    following the types, walks that get stuck dropped, duplicates removed."""
    walks = np.repeat(np.arange(n_target), n_walks)[:, None]
    for a, b in zip(types, types[1:]):
        M = adjacency[(a, b)]
        cur = walks[:, -1]
        deg = M.indptr[cur + 1] - M.indptr[cur]
        ok = deg > 0
        walks, cur, deg = walks[ok], cur[ok], deg[ok]
        nxt = M.indices[M.indptr[cur] + (rng.random(len(cur)) * deg).astype(np.int64)]
        walks = np.hstack([walks, nxt[:, None]])
    return np.unique(walks, axis=0).astype(np.int64)
