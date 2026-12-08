from __future__ import annotations

import copy
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


class ModelManager:
    """A node classifier trained on one split at a time; a subclass gives its name (its key in cfg["models"])
    and the network (build_network). Training runs on the GPU if there is one (the graph tensors a subclass gives
    the network must be on self.device); the logits are returned on the CPU."""

    name = "model"

    def __init__(self, cfg: dict[str, Any], data) -> None:
        self.cfg, self.data = cfg, data
        self.model_cfg = cfg["models"][self.name]
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def build_network(self) -> nn.Module:
        """A new, untrained network: x (n, n_features) -> logits (n, n_classes)."""
        raise NotImplementedError

    def fit(self, train_idx: torch.Tensor, val_idx: torch.Tensor, seed: int) -> torch.Tensor:
        """Train one network; returns the logits of every node."""
        m = self.model_cfg
        x, y = self.data.x.to(self.device), self.data.y.to(self.device)
        train_idx, val_idx = train_idx.to(self.device), val_idx.to(self.device)
        torch.manual_seed(seed)
        net = self.build_network().to(self.device)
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
            return net(x).cpu()

    def accuracy(self, logits: torch.Tensor, idx: torch.Tensor) -> float:
        return (logits[idx].argmax(1) == self.data.y[idx]).float().mean().item()
