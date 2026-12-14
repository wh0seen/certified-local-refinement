"""The bottleneck adapter and its unfolding to a plain ReLU network (paper Section 5.1).

Correction on the last hidden activation h_L (>= 0):

    Phi(x) = W_out W_up ReLU(W_down h_L(x) + b_down),   M := W_out W_up,   N'(x) = N(x) + Phi(x).

Trainable parameters are the down-projection (W_down, b_down) and the up-projection W_up; the
readout W_out is frozen and enters only through the product M (so M is derived, not a parameter).
``unfold`` realises N' as a plain feed-forward ReLU network (Lemma 1): one hidden layer of
n_L + d units is appended, reproducing h_L (ReLU is identity on h_L >= 0) and carrying the d
adapter units, with a single linear readout [W_out | M].
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from .networks import ReLUNetwork


class BottleneckAdapter(nn.Module):
    def __init__(self, base: ReLUNetwork, d: int, seed: int = 0, dtype=torch.float64):
        super().__init__()
        if base.L < 1:
            raise ValueError("base network must have >= 1 hidden layer (h_L must be a ReLU output)")
        self.d = int(d)
        self.n_L = base.n_L
        self.m = base.output_dim
        g = torch.Generator().manual_seed(seed)
        scale = 1.0 / np.sqrt(self.n_L)

        self.W_down = nn.Parameter(scale * torch.randn(self.d, self.n_L, generator=g, dtype=dtype))
        self.b_down = nn.Parameter(torch.zeros(self.d, dtype=dtype))

        self.W_up = nn.Parameter(torch.zeros(self.n_L, self.d, dtype=dtype))

        self.register_buffer("W_out", torch.tensor(base.W_out, dtype=dtype))


    def M(self) -> torch.Tensor:
        return self.W_out @ self.W_up

    def forward(self, h_features: torch.Tensor) -> torch.Tensor:
        """Phi given last-hidden features h_L, shape (n, n_L) -> (n, m)."""
        z = h_features @ self.W_down.T + self.b_down
        a = torch.relu(z)
        return a @ self.M().T


    def neurons(self) -> tuple[np.ndarray, np.ndarray]:
        """(W_down, b_down) as numpy — the (w_p, b_p) constrained to the locality set."""
        return (self.W_down.detach().cpu().numpy().copy(),
                self.b_down.detach().cpu().numpy().copy())

    def set_neurons(self, W_down: np.ndarray, b_down: np.ndarray) -> None:
        with torch.no_grad():
            self.W_down.copy_(torch.as_tensor(W_down, dtype=self.W_down.dtype))
            self.b_down.copy_(torch.as_tensor(b_down, dtype=self.b_down.dtype))

    def M_np(self) -> np.ndarray:
        return self.M().detach().cpu().numpy().copy()

    def phi_np(self, base: ReLUNetwork, x: np.ndarray) -> np.ndarray:
        h = base.features(x)
        z = h @ self.W_down.detach().cpu().numpy().T + self.b_down.detach().cpu().numpy()
        return np.maximum(z, 0.0) @ self.M_np().T


def corrected_forward(base: ReLUNetwork, adapter: BottleneckAdapter, x: np.ndarray) -> np.ndarray:
    """N'(x) = N(x) + Phi(x), numpy."""
    return base.forward(x) + adapter.phi_np(base, x)


def unfold(base: ReLUNetwork, adapter: BottleneckAdapter) -> ReLUNetwork:
    """Realise N' = N + Phi as a plain feed-forward ReLU network (Lemma 1)."""
    W_down, b_down = adapter.neurons()
    M = adapter.M_np()
    n_L, d = base.n_L, adapter.d


    weights = [w.copy() for w in base.W[:base.L]]
    biases = [b.copy() for b in base.b[:base.L]]


    W_tilde = np.vstack([np.eye(n_L), W_down])
    b_tilde = np.concatenate([np.zeros(n_L), b_down])
    weights.append(W_tilde)
    biases.append(b_tilde)


    W_tilde_out = np.hstack([base.W_out, M])
    weights.append(W_tilde_out)
    biases.append(base.b_out.copy())

    return ReLUNetwork(weights, biases)
