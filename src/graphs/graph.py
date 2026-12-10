from __future__ import annotations

from typing import Any

import numpy as np
import scipy.sparse as sp
import torch

EDGE, LABEL = "edge", "has_label"


class GraphDataManager:

    def __init__(self, cfg: dict[str, Any]) -> None:
        self.cfg = cfg

    def set_graph(self, labels: np.ndarray, features: np.ndarray, edge_index: np.ndarray, n_classes: int) -> None:
        """Store the graph as tensors. relations: the edges of every relation the rules can use (by name);
        here only `edge`, the graph itself."""
        self.x = torch.as_tensor(features, dtype=torch.float32)
        self.y = torch.as_tensor(labels, dtype=torch.long)
        self.edges = torch.as_tensor(edge_index, dtype=torch.long)     # row 0: x, row 1: y (x -> y)
        self.n = len(self.y)
        self.classes = [f"class_{c}" for c in range(n_classes)]
        self.relations: dict[str, torch.Tensor] = {EDGE: self.edges}

    def full_graph(self) -> tuple[sp.csr_matrix, np.ndarray]:
        """The graph walked by the hop neighbourhood of DAPS: undirected binary adjacency over every node, and
        the ids of the classified nodes in it (here the graph itself, node i -> i)."""
        return undirected(self.edges.numpy(), self.n), np.arange(self.n)

    def model_graphs(self) -> dict[str, torch.Tensor]:
        """The graphs a homogeneous GNN (GCN, GAT) can be trained on, by name (the best one on val is kept)."""
        return {EDGE: self.edges}

    def seed(self, k: int) -> int:
        return self.cfg["graph"]["seed"] + k

    def split(self, k: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Stratified split of the labelled nodes, the rest test (sorted indices). Per class, cfg["split"] gives
        either n_train_per_class / n_val_per_class nodes or train_fraction / val_fraction of the class; a dataset
        with its own "split" in its spec (heterogeneous) uses that one instead."""
        sp = getattr(self, "spec", {}).get("split", self.cfg["split"])
        labels = self.y.numpy()
        rng = np.random.default_rng(self.seed(k))
        train, val, test = [], [], []
        for c in range(int(labels.max()) + 1):
            idx = np.where(labels == c)[0]
            rng.shuffle(idx)
            if "train_fraction" in sp:
                n_train = round(sp["train_fraction"] * len(idx))
                n_val = round(sp["val_fraction"] * len(idx))
            else:
                n_train, n_val = sp["n_train_per_class"], sp["n_val_per_class"]
            train.append(idx[:n_train])
            val.append(idx[n_train:n_train + n_val])
            test.append(idx[n_train + n_val:])
        return tuple(torch.tensor(np.sort(np.concatenate(a)), dtype=torch.long) for a in (train, val, test))



def undirected(edges: np.ndarray, n: int) -> sp.csr_matrix:
    """Binary symmetric (n, n) adjacency of the edges (2, m), no self-loops."""
    A = sp.csr_matrix((np.ones(edges.shape[1]), (edges[0], edges[1])), shape=(n, n))
    A = (A + A.T).tocsr()
    A.setdiag(0)
    A.eliminate_zeros()
    A.data[:] = 1.0
    return A


def hop_neighbours(adj: sp.csr_matrix, target: np.ndarray, k: int, seed: int, max_hops: int = 10) -> np.ndarray:
    """Edges (2, m) v -> u between classified nodes (indices into target): for every v, the classified nodes at the
    smallest hop distance d >= 1 from v at which there is at least one (BFS on adj: d = 1, then 2, ... while none is
    found), at most k of them, drawn at random if there are more. Nodes with none within max_hops get no edge."""
    N, n = adj.shape[0], len(target)
    local = np.full(N, -1)
    local[target] = np.arange(n)
    is_target = np.zeros(N, dtype=bool)
    is_target[target] = True
    rng = np.random.default_rng(seed)
    adj = adj.tocsr()

    rows = np.arange(n)                                                   # the nodes still searching
    frontier = sp.csr_matrix((np.ones(n), (np.arange(n), target)), shape=(n, N))
    visited = frontier.copy()
    src, dst = [], []
    for _ in range(max_hops):
        nxt = (frontier @ adj).tocsr()
        nxt.data[:] = 1.0
        nxt = (nxt - nxt.multiply(visited)).tocsr()                      # the nodes first reached at this distance
        nxt.eliminate_zeros()
        coo = nxt.tocoo()
        hit = is_target[coo.col]
        r, c = coo.row[hit], local[coo.col[hit]]
        if len(r):                                                        # at most k per node, at random
            order = np.lexsort((rng.random(len(r)), r))
            r, c = r[order], c[order]
            first = np.searchsorted(r, r)
            keep = np.arange(len(r)) - first < k
            src.append(rows[r[keep]])
            dst.append(c[keep])
        searching = np.setdiff1d(np.arange(len(rows)), np.unique(r))
        if len(searching) == 0:
            break
        rows = rows[searching]
        frontier, visited = nxt[searching], (visited + nxt)[searching].tocsr()
    if not src:
        return np.zeros((2, 0), dtype=np.int64)
    return np.vstack([np.concatenate(src), np.concatenate(dst)]).astype(np.int64)
