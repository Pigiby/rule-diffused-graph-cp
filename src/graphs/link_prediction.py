from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import scipy.sparse as sp
import torch


def binary_csr(rows: np.ndarray, cols: np.ndarray, shape: tuple[int, int]) -> sp.csr_matrix:
    M = sp.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=shape)
    M.data[:] = 1.0
    return M


class LastFMLinks:
    """Last.fm (the dataset of MAGNN, Fu et al. 2020): users, artists, tags; the links user -> artist to predict
    (interacts), the friendships user - user and the tags artist - tag. Loaded once; split(k) gives split k."""

    def __init__(self, cfg: dict[str, Any]) -> None:
        from torch_geometric.datasets import LastFM

        self.cfg = cfg
        g = LastFM(str(Path(cfg["data_dir"]) / "lastfm"))[0]
        self.num_nodes = {t: g[t].num_nodes for t in ("user", "artist", "tag")}
        self.n_users, self.n_artists = self.num_nodes["user"], self.num_nodes["artist"]
        ua = g["user", "to", "artist"]
        pos = torch.cat([ua.edge_index, ua.val_pos_edge_index, ua.test_pos_edge_index], 1).numpy()
        self.interactions = np.unique(pos, axis=1)                             # (2, P) every interaction
        self.friends = g["user", "to", "user"].edge_index.numpy()              # symmetric
        self.tags = g["artist", "to", "tag"].edge_index.numpy()
        self.known_keys = np.unique(self.interactions[0].astype(np.int64) * self.n_artists + self.interactions[1])

    def split(self, k: int) -> "LinkSplit":
        return LinkSplit(self, k)


class LinkSplit:
    """Split k (seed cfg["seed"] + k), as in MAGNN: a share cfg["split"]["observed"] of the interactions is observed
    (the graph of the models and their training positives), cfg["split"]["validation"] validation, the rest test.
    Every validation / test positive gets a negative: a uniform random (user, artist) pair that is no interaction.
    The candidate pairs to classify (no_link 0 / link 1) are the test pairs; the known links are the observed and
    the validation interactions."""

    def __init__(self, data: LastFMLinks, k: int) -> None:
        cfg = data.cfg
        self.data, self.k, self.seed = data, k, cfg["seed"] + k
        self.num_nodes, self.n_users, self.n_artists = data.num_nodes, data.n_users, data.n_artists
        self.friends, self.tags = data.friends, data.tags
        rng = np.random.default_rng(self.seed)
        P = data.interactions.shape[1]
        perm = rng.permutation(P)
        n_obs, n_val = round(cfg["split"]["observed"] * P), round(cfg["split"]["validation"] * P)
        self.observed = data.interactions[:, perm[:n_obs]]
        self.val_pos = data.interactions[:, perm[n_obs:n_obs + n_val]]
        self.test_pos = data.interactions[:, perm[n_obs + n_val:]]
        self.val_pairs, self.val_y = self.with_negatives(self.val_pos, rng)
        self.test_pairs, self.test_y = self.with_negatives(self.test_pos, rng)

        nu, na, nt = self.n_users, self.n_artists, self.num_nodes["tag"]
        self.UA = binary_csr(*self.observed, (nu, na))
        FR, AT = binary_csr(*self.friends, (nu, nu)), binary_csr(*self.tags, (na, nt))
        self.adjacency = {("user", "artist"): self.UA, ("artist", "user"): self.UA.T.tocsr(),
                          ("user", "user"): FR, ("artist", "tag"): AT, ("tag", "artist"): AT.T.tocsr()}
        known = np.hstack([self.observed, self.val_pos])
        self.known_keys = np.unique(known[0].astype(np.int64) * na + known[1])

    def with_negatives(self, pos: np.ndarray, rng: np.random.Generator) -> tuple[torch.Tensor, torch.Tensor]:
        """The positives and one uniform random pair per positive that is no interaction; labels 1 / 0."""
        n, na, out = pos.shape[1], self.n_artists, []
        while sum(len(o) for o in out) < n:
            u, a = rng.integers(self.n_users, size=2 * n), rng.integers(na, size=2 * n)
            ok = ~np.isin(u.astype(np.int64) * na + a, self.data.known_keys)
            out.append(np.vstack([u[ok], a[ok]]).T)
        neg = np.vstack(out)[:n].T
        return torch.as_tensor(np.hstack([pos, neg])), torch.cat([torch.ones(n), torch.zeros(n)])

    def sample_negatives(self, n: int, rng: np.random.Generator) -> np.ndarray:
        """Training negatives of the models: uniform random pairs (not checked: rare collisions)."""
        return np.vstack([rng.integers(self.n_users, size=n), rng.integers(self.n_artists, size=n)])

    def is_known(self, u: np.ndarray, a: np.ndarray) -> np.ndarray:
        """Whether (u, a) is a known link (observed or validation interaction)."""
        keys = u.astype(np.int64) * self.n_artists + a
        pos = np.minimum(np.searchsorted(self.known_keys, keys), len(self.known_keys) - 1)
        return self.known_keys[pos] == keys
