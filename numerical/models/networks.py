"""A minimal feed-forward ReLU network the refinement engine operates on.

Matches the network of Section 3 of the paper: hidden layers ``h_ell = ReLU(W_ell h_{ell-1} + b_ell)``
for ``ell = 1..L`` and an affine readout ``N(x) = W_out h_L + b_out``. Weights are stored as
numpy arrays (float64) so the linear-algebra used by the oracle, projection and floors is exact;
``features`` returns the last hidden activation ``h_L`` (nonnegative, a ReLU output), which is
where the adapter attaches (Section 5.1).
"""
from __future__ import annotations

from typing import List, Sequence

import numpy as np
import torch
import torch.nn as nn


def _relu(z: np.ndarray) -> np.ndarray:
    return np.maximum(z, 0.0)


class ReLUNetwork:
    def __init__(self, weights: Sequence[np.ndarray], biases: Sequence[np.ndarray]):
        if len(weights) != len(biases):
            raise ValueError("weights and biases must have equal length")
        if len(weights) < 1:
            raise ValueError("need at least the output layer")
        self.W: List[np.ndarray] = [np.asarray(w, dtype=float) for w in weights]
        self.b: List[np.ndarray] = [np.asarray(b, dtype=float).ravel() for b in biases]
        for k, (w, b) in enumerate(zip(self.W, self.b)):
            if w.shape[0] != b.size:
                raise ValueError(f"layer {k}: weight rows {w.shape[0]} != bias size {b.size}")

        self.L = len(self.W) - 1


    @property
    def input_dim(self) -> int:
        return self.W[0].shape[1]

    @property
    def output_dim(self) -> int:
        return self.W[-1].shape[0]

    @property
    def n_L(self) -> int:
        """Width of the last hidden layer (feature dimension)."""
        if self.L == 0:
            return self.input_dim
        return self.W[self.L - 1].shape[0]

    @property
    def hidden_sizes(self) -> List[int]:
        return [self.W[k].shape[0] for k in range(self.L)]

    @property
    def W_out(self) -> np.ndarray:
        return self.W[-1]

    @property
    def b_out(self) -> np.ndarray:
        return self.b[-1]


    def _hidden(self, x: np.ndarray) -> np.ndarray:
        a = np.atleast_2d(np.asarray(x, dtype=float))
        for k in range(self.L):
            a = _relu(a @ self.W[k].T + self.b[k])
        return a

    def features(self, x: np.ndarray) -> np.ndarray:
        """Last hidden activation h_L, shape (n, n_L)."""
        return self._hidden(x)

    def forward(self, x: np.ndarray) -> np.ndarray:
        h = self._hidden(x)
        return h @ self.W_out.T + self.b_out

    __call__ = forward


    @classmethod
    def from_onnx(cls, path: str) -> "ReLUNetwork":
        """Load an exported MLP (Gemm/Relu, ..., Gemm) back into a ReLUNetwork for fast eval."""
        import onnx
        from onnx import numpy_helper
        model = onnx.load(path)
        inits = {i.name: numpy_helper.to_array(i) for i in model.graph.initializer}
        weights, biases = [], []
        for node in model.graph.node:
            if node.op_type in ("Gemm", "MatMul"):
                W = np.asarray(inits[node.input[1]], dtype=float)
                trans_b = any(a.name == "transB" and a.i == 1 for a in node.attribute)
                if not trans_b:
                    W = W.T
                if len(node.input) > 2 and node.input[2] in inits:
                    b = np.asarray(inits[node.input[2]], dtype=float).ravel()
                else:
                    b = np.zeros(W.shape[0])
                weights.append(W); biases.append(b)
        return cls(weights, biases)

    @classmethod
    def from_torch(cls, module: nn.Module) -> "ReLUNetwork":
        """Parse an ``nn.Sequential`` of Linear/ReLU (…, Linear). ``SimpleNN`` compatible."""
        seq = module.network if hasattr(module, "network") else module
        linears = [m for m in seq.modules() if isinstance(m, nn.Linear)]
        if not linears:
            raise ValueError("no Linear layers found")
        weights = [lin.weight.detach().cpu().numpy().astype(float) for lin in linears]
        biases = [lin.bias.detach().cpu().numpy().astype(float) for lin in linears]
        return cls(weights, biases)

    def to_torch(self, dtype=torch.float64) -> nn.Sequential:
        """Rebuild a plain nn.Sequential (Linear, ReLU, …, Linear)."""
        layers: List[nn.Module] = []
        for k in range(len(self.W)):
            lin = nn.Linear(self.W[k].shape[1], self.W[k].shape[0])
            with torch.no_grad():
                lin.weight.copy_(torch.tensor(self.W[k], dtype=torch.float32))
                lin.bias.copy_(torch.tensor(self.b[k], dtype=torch.float32))
            lin = lin.to(dtype)
            layers.append(lin)
            if k < self.L:
                layers.append(nn.ReLU())
        return nn.Sequential(*layers)

    def torch_features(self, x: torch.Tensor) -> torch.Tensor:
        """Last hidden activation as a torch tensor (constant; the base net is frozen)."""
        a = x
        for k in range(self.L):
            W = torch.tensor(self.W[k], dtype=x.dtype, device=x.device)
            b = torch.tensor(self.b[k], dtype=x.dtype, device=x.device)
            a = torch.relu(a @ W.T + b)
        return a
