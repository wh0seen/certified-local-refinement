"""Projected training of the adapter: ``Train(H_off)`` (paper Section 5.4, Algorithm 1, line 6).

The base net is frozen, so the correction fits the residual r(x) = f(x) - N(x) on R:
e_i = || r(x_i) - Phi(x_i) ||_inf over N sampled points, minimised through the log-sum-exp
surrogate  L = tau * log( (1/N) sum exp(e_i / tau) ). Each step is a gradient step on L
followed by the Euclidean projection Pi of every neuron (w_p, b_p) back onto Omega(H_off).
Only the final projection matters for the locality guarantee (Section 5.4), so ``project_every``
may be raised for speed; a projection is always applied at the end.
"""
from __future__ import annotations

from typing import Callable, Dict, List, Optional, Sequence

import numpy as np
import torch

from ..models.adapter import BottleneckAdapter
from ..models.networks import ReLUNetwork
from ..utils.geometry import Box, as_boxes
from .locality import LocalitySet

TargetFn = Callable[[np.ndarray], np.ndarray]


def sample_region(region: Sequence[Box], n: int, rng: np.random.Generator) -> np.ndarray:
    """n points spread over a union of boxes, allocated by volume."""
    boxes = as_boxes(region)
    vols = np.array([np.prod(b.hi - b.lo) for b in boxes], dtype=float)
    if vols.sum() <= 0:
        counts = np.full(len(boxes), n // len(boxes))
    else:
        counts = np.floor(n * vols / vols.sum()).astype(int)
    counts[0] += n - counts.sum()
    return np.vstack([b.sample(c, rng) for b, c in zip(boxes, counts) if c > 0])


def _project_all(adapter: BottleneckAdapter, loc: LocalitySet, margin: float) -> None:
    if len(loc) == 0:
        return
    W_down, b_down = adapter.neurons()
    Wp, bp = loc.project_neurons(W_down, b_down, margin=margin)
    adapter.set_neurons(Wp, bp)


def train_adapter(
    base: ReLUNetwork,
    adapter: BottleneckAdapter,
    f: TargetFn,
    region: Sequence[Box],
    loc: LocalitySet,
    *,
    n_samples: int = 2000,
    tau: Optional[float] = None,
    lr: float = 1e-2,
    epochs: int = 1000,
    patience: int = 120,
    project_every: int = 1,
    margin: float = 0.0,
    seed: int = 0,
    points: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """Fit the adapter under the current locality set; returns a small info dict."""
    rng = np.random.default_rng(seed)
    X = points if points is not None else sample_region(region, n_samples, rng)
    dtype = adapter.W_down.dtype


    residual = f(X) - base.forward(X)
    R = torch.tensor(residual, dtype=dtype)
    H = base.torch_features(torch.tensor(X, dtype=dtype))

    e0 = float(np.max(np.max(np.abs(residual), axis=1)))
    if tau is None:
        tau = max(1e-4, 0.05 * e0)
    logN = np.log(H.shape[0])

    opt = torch.optim.Adam(adapter.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 1e-2)


    best = e0
    best_state = {k: v.detach().clone() for k, v in adapter.state_dict().items()}
    wait = 0
    epochs_run = 0
    for epoch in range(epochs):
        epochs_run = epoch + 1
        opt.zero_grad()
        phi = adapter(H)
        e = torch.max(torch.abs(R - phi), dim=1).values
        loss = tau * (torch.logsumexp(e / tau, dim=0) - logN)
        loss.backward()
        opt.step()
        sched.step()
        if epoch % project_every == 0:
            _project_all(adapter, loc, margin)
            with torch.no_grad():
                cur = float(torch.max(torch.abs(R - adapter(H)), dim=1).values.max())
            if cur < best - 1e-9:
                best, wait = cur, 0
                best_state = {k: v.detach().clone() for k, v in adapter.state_dict().items()}
        wait += 1
        if wait >= patience:
            break

    adapter.load_state_dict(best_state)
    _project_all(adapter, loc, margin)

    with torch.no_grad():
        max_err = float(torch.max(torch.abs(R - adapter(H)), dim=1).values.max())
    return {
        "max_error": max_err,
        "base_max_error": e0,
        "tau": float(tau),
        "epochs_run": epochs_run,
        "H_size": len(loc),
        "n_points": int(H.shape[0]),
    }
