"""Tests for the MILP separation oracle (Section 5.3, Algorithm 1).

Run:  python -m numerical.tests.test_oracle
"""
from __future__ import annotations

import os
import sys

import numpy as np

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from numerical.models.networks import ReLUNetwork
from numerical.utils.geometry import Box, complement
from numerical.refinement.oracle import _BoxModel, separation_oracle


def _rng(seed=0):
    return np.random.default_rng(seed)


def _random_net(rng, in_dim=2, hidden=(6, 5), out_dim=2):
    sizes = [in_dim, *hidden, out_dim]
    W = [rng.standard_normal((sizes[k + 1], sizes[k])) for k in range(len(sizes) - 1)]
    b = [rng.standard_normal(sizes[k + 1]) for k in range(len(sizes) - 1)]
    return ReLUNetwork(W, b)


def test_box_max_is_exact():
    """Oracle max over a box matches (>=) a dense grid, and its argmax truly attains it."""
    rng = _rng(1)
    net = _random_net(rng)
    box = Box([-1.0, -1.0], [1.0, 1.0])
    model = _BoxModel(net, box)
    grid = box.grid(120)
    H = net.features(grid)
    for _ in range(6):
        w = rng.standard_normal(net.n_L)
        b = float(rng.standard_normal())
        mu, y = model.maximize(w, b)
        grid_max = float(np.max(H @ w + b))

        assert mu >= grid_max - 1e-6, f"mu {mu} < grid max {grid_max}"

        val_at_y = float((net.features(y) @ w + b)[0])
        assert abs(val_at_y - mu) < 1e-4, f"y* value {val_at_y} != mu {mu}"

        assert mu - grid_max < 0.25


def test_off_neuron_reports_nonpositive():
    rng = _rng(2)
    net = _random_net(rng)
    box = Box([-1.0, -1.0], [1.0, 1.0])
    model = _BoxModel(net, box)

    mu, y = model.maximize(np.zeros(net.n_L), -1.0)
    assert abs(mu + 1.0) < 1e-6


def test_separation_over_complement():
    """Full Oracle(W_down,b_down) over X\\R: worst value >= brute force, argmax in X\\R."""
    rng = _rng(3)
    net = _random_net(rng, hidden=(6, 6))
    X = Box([-1.5, -1.5], [1.5, 1.5])
    R = Box([-0.5, -0.5], [0.5, 0.5])
    comp = complement(X, [R])
    d = 3
    W_down = rng.standard_normal((d, net.n_L))
    b_down = rng.standard_normal(d)

    res = separation_oracle(net, W_down, b_down, comp)

    pts = np.vstack([c.grid(40) for c in comp])
    H = net.features(pts)
    vals = H @ W_down.T + b_down
    brute = float(vals.max())
    assert res.mu >= brute - 1e-6, f"oracle {res.mu} < brute {brute}"

    assert res.y_star is not None
    assert X.contains(res.y_star) and not R.contains(res.y_star, tol=-1e-6)
    val = float((net.features(res.y_star) @ W_down[res.neuron] + b_down[res.neuron])[0])
    assert abs(val - res.mu) < 1e-4


def _run_all():
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for t in tests:
        t()
        print(f"  PASS  {t.__name__}")
    print(f"\n{len(tests)}/{len(tests)} oracle tests passed.")


if __name__ == "__main__":
    _run_all()
