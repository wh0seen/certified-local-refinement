"""Tests for the pure/solver-light foundation: geometry, network, adapter+unfold, locality.

Run:  python -m numerical.tests.test_foundation   (from the repo root)

Covers the adapter and its unfolding into a plain ReLU network (Lemma 1 of the main paper).
"""
from __future__ import annotations

import os
import sys

import numpy as np


_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import torch

from numerical.utils.geometry import Box, complement
from numerical.models.networks import ReLUNetwork
from numerical.models.adapter import BottleneckAdapter, corrected_forward, unfold
from numerical.refinement.locality import LocalitySet, in_convex_hull


def _rng(seed=0):
    return np.random.default_rng(seed)


def _random_net(rng, in_dim=2, hidden=(6, 5), out_dim=2):
    sizes = [in_dim, *hidden, out_dim]
    W = [rng.standard_normal((sizes[k + 1], sizes[k])) for k in range(len(sizes) - 1)]
    b = [rng.standard_normal(sizes[k + 1]) for k in range(len(sizes) - 1)]
    return ReLUNetwork(W, b)


def test_box_basics():
    box = Box([-1.0, 0.0], [1.0, 2.0])
    assert box.dim == 2
    assert np.allclose(box.center, [0.0, 1.0])
    assert box.contains([0.0, 1.0]) and not box.contains([2.0, 1.0])
    pts = box.sample(1000, _rng())
    assert np.all(pts >= box.lo) and np.all(pts <= box.hi)


def test_complement_partitions():
    X = Box([-2.0, -2.0], [2.0, 2.0])
    R = Box([-0.5, -0.5], [0.5, 0.5])
    comp = complement(X, [R])
    assert len(comp) >= 1
    rng = _rng(1)
    pts = X.sample(5000, rng)
    for p in pts:
        in_R = R.contains(p, tol=-1e-6)
        in_comp = any(c.contains(p, tol=-1e-6) for c in comp)
        if in_R:
            assert not in_comp, f"{p} is in R but also in a complement box"

    for p in [np.array([1.5, 1.5]), np.array([-1.5, 0.0]), np.array([0.0, 1.9])]:
        assert any(c.contains(p) for c in comp), f"{p} not covered by complement"

    for c in comp:
        assert X.contains(c.lo) and X.contains(c.hi)


def test_network_matches_torch():
    rng = _rng(2)
    net = _random_net(rng)
    seq = net.to_torch().double()
    x = rng.standard_normal((20, net.input_dim))
    y_np = net.forward(x)
    with torch.no_grad():
        y_t = seq(torch.tensor(x, dtype=torch.float64)).numpy()
    assert np.allclose(y_np, y_t, atol=1e-9)

    h = net.features(x)
    assert h.shape == (20, net.n_L) and np.all(h >= 0)


def test_from_torch_roundtrip():
    rng = _rng(3)
    net = _random_net(rng)
    net2 = ReLUNetwork.from_torch(net.to_torch())
    x = rng.standard_normal((10, net.input_dim))
    assert np.allclose(net.forward(x), net2.forward(x), atol=1e-9)


def test_unfold_equals_corrected():
    rng = _rng(4)
    net = _random_net(rng, hidden=(7, 4))
    ad = BottleneckAdapter(net, d=3, seed=1)

    with torch.no_grad():
        ad.W_up.copy_(torch.tensor(0.5 * rng.standard_normal((net.n_L, 3)), dtype=torch.float64))
        ad.W_down.copy_(torch.tensor(rng.standard_normal((3, net.n_L)), dtype=torch.float64))
        ad.b_down.copy_(torch.tensor(rng.standard_normal(3), dtype=torch.float64))
    x = rng.standard_normal((50, net.input_dim))
    unfolded = unfold(net, ad)
    assert np.allclose(corrected_forward(net, ad, x), unfolded.forward(x), atol=1e-9)

    assert unfolded.hidden_sizes[-1] == net.n_L + ad.d
    assert unfolded.output_dim == net.output_dim


def test_zero_upprojection_is_identity():
    rng = _rng(5)
    net = _random_net(rng)
    ad = BottleneckAdapter(net, d=4, seed=2)
    x = rng.standard_normal((30, net.input_dim))
    assert np.allclose(corrected_forward(net, ad, x), net.forward(x), atol=1e-12)
    assert np.allclose(unfold(net, ad).forward(x), net.forward(x), atol=1e-9)


def test_projection_feasible_and_idempotent():
    rng = _rng(6)
    n_L = 5
    loc = LocalitySet(n_L)
    for _ in range(6):
        loc.add(rng.standard_normal(n_L))
    w = rng.standard_normal(n_L)
    b = float(rng.standard_normal())
    wp, bp = loc.project(w, b)
    assert loc.contains(wp, bp, tol=1e-6), "projected neuron not in Omega"

    wpp, bpp = loc.project(wp, bp)
    assert np.allclose(wp, wpp, atol=1e-6) and abs(bp - bpp) < 1e-6

    w0, b0 = loc.project(np.zeros(n_L), -1.0)
    assert np.allclose(w0, 0, atol=1e-6) and b0 <= 1e-6


def test_projection_is_nearest_point():
    rng = _rng(7)
    n_L = 3
    loc = LocalitySet(n_L)
    for _ in range(5):
        loc.add(rng.standard_normal(n_L))
    w = rng.standard_normal(n_L)
    b = float(rng.standard_normal())
    wp, bp = loc.project(w, b)
    z0 = np.concatenate([w, [b]])
    zp = np.concatenate([wp, [bp]])
    d_proj = np.linalg.norm(zp - z0)

    for _ in range(2000):
        wc = rng.standard_normal(n_L)
        bc = float(rng.standard_normal()) * 3
        if loc.contains(wc, bc, tol=0.0):
            zc = np.concatenate([wc, [bc]])
            assert np.linalg.norm(zc - z0) >= d_proj - 1e-5


def test_reachable_matches_hull_membership():
    rng = _rng(8)
    n_L = 3
    loc = LocalitySet(n_L)
    Hs = [rng.standard_normal(n_L) for _ in range(8)]
    for eta in Hs:
        loc.add(eta)
    H = np.vstack(Hs)

    lam = rng.random(len(Hs)); lam /= lam.sum()
    q_in = H.T @ lam
    reach_in, opt_in, _, _ = loc.reachable(q_in)
    assert in_convex_hull(H, q_in)
    assert not reach_in, f"interior point reported reachable (opt={opt_in})"

    q_out = H.mean(axis=0) + 100.0 * np.ones(n_L)
    reach_out, opt_out, w_out, b_out = loc.reachable(q_out)
    assert not in_convex_hull(H, q_out)
    assert reach_out and opt_out > 0

    assert loc.contains(w_out, b_out, tol=1e-6)
    assert w_out @ q_out + b_out > 0


def _run_all():
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    passed = 0
    for t in tests:
        t()
        print(f"  PASS  {t.__name__}")
        passed += 1
    print(f"\n{passed}/{len(tests)} foundation tests passed.")


if __name__ == "__main__":
    _run_all()
