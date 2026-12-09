from __future__ import annotations

from typing import Any

import numpy as np
import scipy.sparse as sp
import torch
import torch.nn as nn
import torch.nn.functional as F

from models.dirgnn import directed_adjacency, to_torch
from models.model_manager import ModelManager


class MagNet(ModelManager):
    """MagNet (Zhang et al., NeurIPS 2021): Chebyshev convolutions (order K) with the normalised magnetic
    Laplacian of the directed graph,
        H^(q) = D_s^-1/2 A_s D_s^-1/2 * exp(i Theta),  A_s = (A + A^T) / 2,  Theta = 2 pi q (A - A^T),
        L~ = 2 L / lambda_max - I = -H^(q)  (lambda_max = 2, L = I - H^(q), self-loops added to A_s),
    complex features (real, imaginary; both start from x), complex ReLU (keeps the entries with real part >= 0),
    then the real and imaginary parts are concatenated and classified by a linear layer.
    The charge q is chosen on val among model_cfg["q"] (every value is one candidate graph)."""

    name = "MagNet"

    def __init__(self, cfg: dict[str, Any], data) -> None:
        super().__init__(cfg, data)
        A = directed_adjacency(data.edges, data.n)
        self.operators = {f"q={q:g}": tuple(t.to(self.device) for t in magnetic_operator(A, q))
                          for q in self.model_cfg["q"]}

    def graphs(self) -> dict[str, Any]:
        return self.operators

    def build_network(self, graph: tuple[torch.Tensor, torch.Tensor]) -> nn.Module:
        m = self.model_cfg
        return MagNetNetwork(self.data.x.shape[1], m["hidden"], len(self.data.classes), *graph, m["K"],
                             m["layers"], m["dropout"])


class MagNetNetwork(nn.Module):

    def __init__(self, in_channels: int, hidden: int, n_classes: int, L_re: torch.Tensor, L_im: torch.Tensor,
                 K: int = 1, layers: int = 2, dropout: float = 0.5) -> None:
        super().__init__()
        self.L_re, self.L_im, self.K, self.dropout = L_re, L_im, K, dropout
        dims = [in_channels] + [hidden] * layers
        self.weights = nn.ModuleList(nn.ModuleList(nn.Linear(a, b, bias=False) for _ in range(K + 1))
                                     for a, b in zip(dims, dims[1:]))
        self.bias = nn.ParameterList(nn.Parameter(torch.zeros(b)) for b in dims[1:])
        self.classify = nn.Linear(2 * hidden, n_classes)

    def apply_L(self, re: torch.Tensor, im: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """(L_re + i L_im)(re + i im)."""
        mm = torch.sparse.mm
        return mm(self.L_re, re) - mm(self.L_im, im), mm(self.L_im, re) + mm(self.L_re, im)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        re, im = x, x
        for ws, b in zip(self.weights, self.bias):
            # Chebyshev basis T_0 = X, T_1 = L~ X, T_k = 2 L~ T_{k-1} - T_{k-2}
            t_prev, t = (re, im), self.apply_L(re, im)
            out_re, out_im = ws[0](re), ws[0](im)
            for k in range(1, self.K + 1):
                if k > 1:
                    lr, li = self.apply_L(*t)
                    t_prev, t = t, (2 * lr - t_prev[0], 2 * li - t_prev[1])
                out_re, out_im = out_re + ws[k](t[0]), out_im + ws[k](t[1])
            out_re, out_im = out_re + b, out_im + b
            keep = (out_re >= 0).to(out_re.dtype)                                    # complex ReLU
            re = F.dropout(out_re * keep, p=self.dropout, training=self.training)
            im = F.dropout(out_im * keep, p=self.dropout, training=self.training)
        return self.classify(torch.cat([re, im], dim=1))


def magnetic_operator(A: sp.csr_matrix, q: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Real and imaginary parts of the rescaled Laplacian L~ = -D_s^-1/2 A_s D_s^-1/2 * exp(i Theta)
    (A_s with self-loops)."""
    n = A.shape[0]
    A_s = ((A + A.T) / 2 + sp.eye(n)).tocsr()
    d = np.asarray(A_s.sum(1)).ravel() ** -0.5
    H = (sp.diags(d) @ A_s @ sp.diags(d)).tocsr()
    theta = (2 * np.pi * q * (A - A.T)).tocsr()
    H = H.tocoo()
    th = np.asarray(theta[H.row, H.col]).ravel()
    re = sp.csr_matrix((-H.data * np.cos(th), (H.row, H.col)), shape=(n, n))
    im = sp.csr_matrix((-H.data * np.sin(th), (H.row, H.col)), shape=(n, n))
    return to_torch(re), to_torch(im)
