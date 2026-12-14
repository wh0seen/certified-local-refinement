"""Tests for the achievability floors (Section 5.5).

Run:  python -m numerical.tests.test_floors
"""
from __future__ import annotations

import os
import sys

import numpy as np

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from numerical.models.networks import ReLUNetwork
from numerical.utils.geometry import Box
from numerical.refinement.locality import LocalitySet
from numerical.refinement.floors import (
    frozen_point_floor, piece_count_along_segment, curvature_floor_value,
    estimate_curvature_along_segment, curvature_floor, achievability_floor,
)


def _rng(seed=0):
    return np.random.default_rng(seed)


def _random_net(rng, in_dim=2, hidden=(8, 6), out_dim=2):
    sizes = [in_dim, *hidden, out_dim]
    W = [rng.standard_normal((sizes[k + 1], sizes[k])) for k in range(len(sizes) - 1)]
    b = [rng.standard_normal(sizes[k + 1]) for k in range(len(sizes) - 1)]
    return ReLUNetwork(W, b)


def test_frozen_floor_is_max_base_error_over_frozen():
    rng = _rng(1)
    net = _random_net(rng)
    R = Box([-1.0, -1.0], [1.0, 1.0])
    P = R.sample(30, rng)
    loc = LocalitySet(net.n_L)
    for p in P[:12]:
        loc.add(net.features(p)[0])

    def f(x):
        x = np.atleast_2d(x)
        out = net.forward(x).copy()
        out[:, 0] += np.sum(x ** 2, axis=1)
        return out

    H = net.features(P)
    errs = np.max(np.abs(f(P) - net.forward(P)), axis=1)
    frozen_mask = np.array([not loc.reachable(H[i])[0] for i in range(len(P))])
    assert frozen_mask[:12].all(), "enclosed points were not all frozen"

    ff = frozen_point_floor(net, f, [R], loc, points=P)
    assert ff.n_frozen == int(frozen_mask.sum())
    assert abs(ff.value - errs[frozen_mask].max()) < 1e-9
    reach, _, _, _ = loc.reachable(net.features(ff.argmax)[0])
    assert not reach


    assert frozen_point_floor(net, f, [R], LocalitySet(net.n_L), points=P).value == 0.0


def test_piece_count_stable_and_pieces_are_affine():
    from numerical.refinement.floors import activation_pattern
    rng = _rng(2)
    net = _random_net(rng, hidden=(10, 8))
    x0 = np.array([-1.3, -0.7])
    u = np.array([1.0, 0.4]); u = u / np.linalg.norm(u)
    T = 2.5


    r1 = piece_count_along_segment(net, x0, u, T, resolution=4000)
    r2 = piece_count_along_segment(net, x0, u, T, resolution=16000)
    assert r1 == r2 and r1 >= 2, (r1, r2)


    ts = np.linspace(0, T, 16000)
    pts = x0[None, :] + ts[:, None] * u[None, :]
    pat = activation_pattern(net, pts)
    bp = np.where(np.any(pat[1:] != pat[:-1], axis=1))[0]
    edges = np.concatenate([[0], bp + 1, [len(ts)]])
    n_ok = 0
    for a, b in zip(edges[:-1], edges[1:]):
        if b - a < 40:
            continue
        H = net.features(pts[a + 4:b - 4])
        assert np.max(np.abs(np.diff(H, n=2, axis=0))) < 1e-6
        n_ok += 1
    assert n_ok >= 2


def test_curvature_estimate_on_quadratic():

    def f(x):
        x = np.atleast_2d(x)
        return np.column_stack([np.sum(x ** 2, axis=1), np.zeros(len(x))])
    x0 = np.array([0.2, -0.3]); u = np.array([1.0, 0.0])
    kappa, sign, comp = estimate_curvature_along_segment(f, x0, u, T=1.0, resolution=600)
    assert abs(kappa - 2.0) < 1e-2 and sign == 1 and comp == 0


def test_curvature_floor_formula_and_monotonicity():
    assert curvature_floor_value(2.0, 1.0, r=0, d=0) == 2.0 / 16.0
    base = curvature_floor_value(2.0, 1.0, r=3, d=4)
    assert curvature_floor_value(2.0, 1.0, r=3, d=5) < base
    assert curvature_floor_value(2.0, 1.0, r=4, d=4) < base
    assert curvature_floor_value(4.0, 1.0, r=3, d=4) > base
    assert curvature_floor_value(2.0, 2.0, r=3, d=4) > base


def test_curvature_floor_integration():
    rng = _rng(4)
    net = _random_net(rng)

    def f(x):
        x = np.atleast_2d(x)
        return np.column_stack([np.sum(x ** 2, axis=1), np.zeros(len(x))])

    x0 = np.array([-1.0, -0.5]); u = np.array([1.0, 0.3]); T = 2.0
    cf = curvature_floor(net, f, x0, u, T, d=5)
    assert abs(cf.kappa - 2.0) < 1e-2
    expected = curvature_floor_value(cf.kappa, T, cf.r, 5)
    assert abs(cf.value - expected) < 1e-12
    assert cf.value > 0


    from numerical.refinement.floors import FrozenFloor
    assert achievability_floor(FrozenFloor(0.1, None, 1, 10), cf) == max(0.1, cf.value)


def _run_all():
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for t in tests:
        t()
        print(f"  PASS  {t.__name__}")
    print(f"\n{len(tests)}/{len(tests)} floor tests passed.")


if __name__ == "__main__":
    _run_all()
