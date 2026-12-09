from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import scipy.sparse as sp
import torch

from graphs.graph import GraphDataManager, undirected


class HeterogeneousDataManager(GraphDataManager):
    """A heterogeneous graph of HAN (DBLP, ACM, IMDB) seen through its metapaths.

    load(name) reads cfg["datasets"][name]: the target node type (features and labels), its symmetric metapaths
    (node types, e.g. APCPA = author, paper, conference, paper, author) and model_metapath (data.edges). Every metapath
    is a relation of the rules (data.relations) and a graph GCN / GAT can be trained on (model_graphs); the rules
    (data.rules) are read from the file spec["rules"], one per line, # comments: e.g.
    has_label(X,class_0) <= APA(X,Y), has_label(Y,class_0).
    The whole heterogeneous graph is kept in data.hetero (MAGNN, HGT, and the hop neighbourhood of DAPS);
    HAN uses the metapath graphs.
    """

    def load(self, name: str) -> None:
        spec = self.cfg["datasets"][name]
        self.name, self.spec = name, spec
        graph = load_pyg(spec["loader"], Path(self.cfg["data_dir"]))
        target = graph[spec["target"]]
        labels = target.y.numpy()
        metapaths = {m: torch.as_tensor(metapath_edges(graph, types), dtype=torch.long)
                     for m, types in spec["metapaths"].items()}
        self.set_graph(labels, target.x.numpy(), metapaths[spec["model_metapath"]], int(labels.max()) + 1)
        self.relations.update(metapaths)
        self.metapaths = list(metapaths)
        self.target = spec["target"]
        self.hetero = {"x": {t: graph[t].x.float() for t in graph.node_types if "x" in graph[t]},
                       "num_nodes": {t: graph[t].num_nodes for t in graph.node_types},
                       "edges": {et: graph[et].edge_index for et in graph.edge_types}}
        self.info = {"dataset": name}
        self.rules = read_rules(Path(spec["rules"]))

    def full_graph(self) -> tuple[sp.csr_matrix, np.ndarray]:
        """Every node of every type (types one after the other, in data.hetero["num_nodes"] order), every edge type,
        undirected; the target nodes are the classified ones."""
        offset, start = {}, 0
        for t, n in self.hetero["num_nodes"].items():
            offset[t], start = start, start + n
        edges = np.hstack([e.numpy() + np.array([[offset[et[0]]], [offset[et[2]]]])
                           for et, e in self.hetero["edges"].items()])
        return undirected(edges, start), offset[self.target] + np.arange(self.n)

    def model_graphs(self) -> dict[str, torch.Tensor]:
        return {m: self.relations[m] for m in self.metapaths}

    def stats(self) -> list[dict[str, Any]]:
        """Per metapath: edges, mean degree, isolated nodes, homophily (labelled pairs)."""
        y = self.y.numpy()
        rows = []
        for m in self.metapaths:
            v, u = self.relations[m].numpy()
            ok = (y[v] >= 0) & (y[u] >= 0)
            rows.append({"metapath": m, "edges": len(v), "mean_degree": len(v) / self.n,
                         "isolated": int(self.n - len(np.unique(v))),
                         "homophily": float((y[v][ok] == y[u][ok]).mean())})
        return rows


def read_rules(path: Path) -> list[str]:
    """The rules of a file: one per line, empty lines and # comments skipped."""
    lines = (line.strip() for line in path.read_text().splitlines())
    return [line for line in lines if line and not line.startswith("#")]


def load_pyg(loader: str, root: Path):
    """The PyG HeteroData of DBLP, IMDB or HGB-ACM (downloaded into root the first time)."""
    from torch_geometric.datasets import DBLP, IMDB, HGBDataset
    if loader == "DBLP":
        return DBLP(str(root / "dblp"))[0]
    if loader == "IMDB":
        return IMDB(str(root / "imdb"))[0]
    if loader.startswith("HGB-"):
        return HGBDataset(str(root / "hgb"), loader.removeprefix("HGB-"))[0]
    raise ValueError(f"unknown loader {loader}")


def relation_matrix(graph, a: str, b: str) -> sp.csr_matrix:
    """Binary (|a|, |b|) matrix of the edges a -> b of every edge type between a and b."""
    M = sp.csr_matrix((graph[a].num_nodes, graph[b].num_nodes))
    for et in graph.edge_types:
        if et[0] == a and et[2] == b:
            src, dst = graph[et].edge_index.numpy()
            M = M + sp.csr_matrix((np.ones(len(src)), (src, dst)), shape=M.shape)
    M.data[:] = 1.0
    return M


def metapath_edges(graph, types: list[str]) -> np.ndarray:
    """Edges (2, m) of a symmetric metapath between target nodes, both directions, no self-loops.
    Two types (e.g. paper, paper): the direct edges in either direction; longer: M = H H^T with H the first half
    of the path (e.g. APCPA: H = author -> paper -> conference)."""
    if len(types) == 2:
        R = relation_matrix(graph, *types)
        M = R + R.T
    else:
        half = types[: len(types) // 2 + 1]
        H = sp.identity(graph[half[0]].num_nodes, format="csr")
        for a, b in zip(half, half[1:]):
            H = H @ relation_matrix(graph, a, b)
            H.data[:] = 1.0
        M = H @ H.T
    M = M.tocsr()
    M.setdiag(0)
    M.eliminate_zeros()
    M = M.tocoo()
    return np.vstack([M.row, M.col]).astype(np.int64)
