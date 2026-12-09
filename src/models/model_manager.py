from __future__ import annotations

import copy
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


class ModelManager:
    """A node classifier trained on one split at a time; a subclass gives its name (its key in cfg["models"])
    and the network (build_network). Training runs on the GPU if there is one (the graph tensors a subclass gives
    the network must be on self.device); the logits are returned on the CPU.
    A subclass with candidate graphs (graphs(): name -> graph, e.g. the metapath graphs for GCN / GAT as in MAGNN)
    is trained on each of them and keeps the one with the best validation accuracy (self.chosen)."""

    name = "model"

    def __init__(self, cfg: dict[str, Any], data) -> None:
        self.cfg, self.data = cfg, data
        self.model_cfg = cfg["models"][self.name]
        self.chosen = ""
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def graphs(self) -> dict[str, Any]:
        """The candidate graphs given to build_network (one candidate, None, if the network has its own)."""
        return {"": None}

    def build_network(self, graph: Any) -> nn.Module:
        """A new, untrained network on graph: x (n, n_features) -> logits (n, n_classes)."""
        raise NotImplementedError

    def fit(self, train_idx: torch.Tensor, val_idx: torch.Tensor, seed: int) -> torch.Tensor:
        """Train one network per candidate graph; returns the logits of every node of the best one on val."""
        best_acc, best_logits = -1.0, None
        for name, graph in self.graphs().items():
            acc, logits = self.fit_one(graph, train_idx, val_idx, seed)
            if acc > best_acc:
                best_acc, best_logits, self.chosen = acc, logits, name
        return best_logits

    def fit_one(self, graph: Any, train_idx: torch.Tensor, val_idx: torch.Tensor, seed: int
                ) -> tuple[float, torch.Tensor]:
        """Train one network on graph (early stopping on the val accuracy); its best val accuracy and logits."""
        m = self.model_cfg
        x, y = self.data.x.to(self.device), self.data.y.to(self.device)
        train_idx, val_idx = train_idx.to(self.device), val_idx.to(self.device)
        torch.manual_seed(seed)
        net = self.build_network(graph).to(self.device)
        opt = torch.optim.Adam(net.parameters(), lr=m["lr"], weight_decay=m["weight_decay"])

        best_acc, best_state, epochs_without_improvement = -1.0, copy.deepcopy(net.state_dict()), 0
        for _ in range(m["max_epochs"]):
            net.train()
            opt.zero_grad()
            F.cross_entropy(net(x)[train_idx], y[train_idx]).backward()
            opt.step()

            net.eval()
            with torch.no_grad():
                val_acc = (net(x)[val_idx].argmax(1) == y[val_idx]).float().mean().item()
            if val_acc > best_acc:
                best_acc, best_state, epochs_without_improvement = val_acc, copy.deepcopy(net.state_dict()), 0
            else:
                epochs_without_improvement += 1
                if epochs_without_improvement >= m["patience"]:
                    break

        net.load_state_dict(best_state)
        net.eval()
        with torch.no_grad():
            return best_acc, net(x).cpu()

    def accuracy(self, logits: torch.Tensor, idx: torch.Tensor) -> float:
        """Accuracy (= micro-F1 for single-label classification)."""
        return (logits[idx].argmax(1) == self.data.y[idx]).float().mean().item()

    def macro_f1(self, logits: torch.Tensor, idx: torch.Tensor) -> float:
        pred, y = logits[idx].argmax(1), self.data.y[idx]
        f1 = []
        for c in range(len(self.data.classes)):
            tp = ((pred == c) & (y == c)).sum().item()
            fp, fn = ((pred == c) & (y != c)).sum().item(), ((pred != c) & (y == c)).sum().item()
            f1.append(2 * tp / max(2 * tp + fp + fn, 1))
        return sum(f1) / len(f1)
