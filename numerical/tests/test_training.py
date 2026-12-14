"""Tests for projected training Train(H_off) (Section 5.4, Algorithm 1, line 6).

Run:  python -m numerical.tests.test_training
"""
from __future__ import annotations

import os
import sys

import numpy as np

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from numerical.models.networks import ReLUNetwork
from numerical.models.adapter import BottleneckAdapter
from numerical.utils.geometry import Box, complement
from numerical.refinement.locality import LocalitySet
from numerical.refinement.training import train_adapter, sample_region


def _rng(seed=0):
    return np.random.default_rng(seed)


def _random_net(rng, in_dim=2, hidden=(8, 6), out_dim=2):
    sizes = [in_dim, *hidden, out_dim]
    W = [rng.standard_normal((sizes[k + 1], sizes[k])) for k in range(len(sizes) - 1)]
    b = [rng.standard_normal(sizes[k + 1]) for k in range(len(sizes) - 1)]
    return ReLUNetwork(W, b)


def _representable_target(net, rng, d):
    """f = N + Phi* with Phi* an adapter of width d (so the residual is exactly fittable)."""
    Wd = rng.standard_normal((d, net.n_L))
    bd = rng.standard_normal(d)
    M = net.W_out @ (0.6 * rng.standard_normal((net.n_L, d)))

    def f(x):
        h = net.features(x)
        z = h @ Wd.T + bd
        return net.forward(x) + np.maximum(z, 0.0) @ M.T
    return f


def test_training_reduces_error():
    rng = _rng(1)
    net = _random_net(rng)
    d = 10
    f = _representable_target(net, rng, d=6)
    R = [Box([-1.0, -1.0], [1.0, 1.0])]
    adapter = BottleneckAdapter(net, d=d, seed=3)
    loc = LocalitySet(net.n_L)
    info = train_adapter(net, adapter, f, R, loc,
                         n_samples=1500, lr=1e-2, epochs=2500, patience=400, seed=0)

    assert info["max_error"] < 0.35 * info["base_max_error"], info
    assert info["base_max_error"] > 1e-3


def test_locality_preserved():
    rng = _rng(2)
    net = _random_net(rng)
    f = _representable_target(net, rng, d=5)
    X = Box([-1.5, -1.5], [1.5, 1.5])
    R = [Box([-0.5, -0.5], [0.5, 0.5])]
    comp = complement(X, R)


    off_pts = sample_region(comp, 400, rng)
    loc = LocalitySet(net.n_L)
    for eta in net.features(off_pts):
        loc.add(eta)

    adapter = BottleneckAdapter(net, d=8, seed=4)
    train_adapter(net, adapter, f, R, loc,
                  n_samples=1200, lr=1e-2, epochs=800, patience=150, seed=1)


    W_down, b_down = adapter.neurons()
    for p in range(adapter.d):
        assert loc.contains(W_down[p], b_down[p], tol=1e-6), f"neuron {p} left Omega"

    phi_off = adapter.phi_np(net, off_pts)
    assert np.max(np.abs(phi_off)) < 1e-6, f"Phi not zero off R: {np.max(np.abs(phi_off))}"


def _run_all():
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for t in tests:
        t()
        print(f"  PASS  {t.__name__}")
    print(f"\n{len(tests)}/{len(tests)} training tests passed.")


if __name__ == "__main__":
    _run_all()
