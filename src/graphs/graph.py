from __future__ import annotations

from typing import Any

import numpy as np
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

    def seed(self, k: int) -> int:
        return self.cfg["graph"]["seed"] + k

    def split(self, k: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Stratified split of the labelled nodes, the rest test (sorted indices). Per class, cfg["split"] gives
        either n_train_per_class / n_val_per_class nodes or train_fraction / val_fraction of the class."""
        sp = self.cfg["split"]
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

