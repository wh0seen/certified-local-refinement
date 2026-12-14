"""End-to-end tests of local_refine (Sections 5.1-5.4 wired together).

Two things are checked separately, because they have different status in the theory:
  * the *guarantees* (convergence, locality off R, frozen points inside R, unfolding) are
    unconditional -- tested on a localized region with a central bump;
  * the *error reduction* is reach-limited (a frozen point cannot be moved, Proposition A.2), so it is
    tested where the correction is free to act (R = X, no off-region constraints).

Run:  python -m numerical.tests.test_refine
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
from numerical.refinement.refine import local_refine
from numerical.refinement.training import sample_region


def _random_net(rng, in_dim=2, hidden=(8, 6), out_dim=2):
    sizes = [in_dim, *hidden, out_dim]
    W = [rng.standard_normal((sizes[k + 1], sizes[k])) for k in range(len(sizes) - 1)]
    b = [rng.standard_normal(sizes[k + 1]) for k in range(len(sizes) - 1)]
    return ReLUNetwork(W, b)


def _bump_target(net, A=1.0, sigma=0.6):
    def f(x):
        x = np.atleast_2d(x)
        bump = A * np.exp(-np.sum(x ** 2, axis=1) / (2 * sigma ** 2))
        return net.forward(x) + bump[:, None]
    return f


def test_local_refine_guarantees():
    """Unconditional guarantees on a localized region (reduction not asserted here)."""
    rng = np.random.default_rng(7)
    net = _random_net(rng)
    f = _bump_target(net)
    X = Box([-2.0, -2.0], [2.0, 2.0])
    R = [Box([-1.0, -1.0], [1.0, 1.0])]

    res = local_refine(net, f, X, R, d=8, seed=1,
                       train_kwargs=dict(n_samples=1200, epochs=700, patience=150, lr=1e-2),
                       max_rounds=15, verbose=True)
    print(f"\n  base_err={res.base_max_error:.4g}  corr_err={res.max_error:.4g}  "
          f"rounds={res.rounds}  converged={res.converged}  |H_off|={res.n_constraints}")

    assert res.converged, "lazy loop did not certify every neuron off outside R"


    comp = complement(X, R)
    off = sample_region(comp, 3000, np.random.default_rng(99))
    assert np.max(np.abs(res.adapter.phi_np(net, off))) < 1e-5
    assert np.allclose(res.unfolded.forward(off), net.forward(off), atol=1e-6)


    onR = sample_region(R, 2000, np.random.default_rng(5))
    assert np.allclose(res.unfolded.forward(onR),
                       net.forward(onR) + res.adapter.phi_np(net, onR), atol=1e-6)


    probe = sample_region(R, 300, np.random.default_rng(3))
    n_frozen = 0
    for x in probe:
        reachable, _, _, _ = res.loc.reachable(net.features(x)[0])
        if not reachable:
            n_frozen += 1
            assert np.max(np.abs(res.adapter.phi_np(net, x[None, :]))) < 1e-6
    print(f"  frozen probe points inside R: {n_frozen}/{len(probe)}")


def test_local_refine_reduces_where_reachable():
    """With R = X there is no off-region, so the correction is free and must cut the error."""
    rng = np.random.default_rng(11)
    net = _random_net(rng)

    d_true = 6
    Wd = rng.standard_normal((d_true, net.n_L))
    bd = rng.standard_normal(d_true)
    M = net.W_out @ (0.6 * rng.standard_normal((net.n_L, d_true)))

    def f(x):
        h = net.features(x)
        return net.forward(x) + np.maximum(h @ Wd.T + bd, 0.0) @ M.T

    X = Box([-1.5, -1.5], [1.5, 1.5])
    res = local_refine(net, f, X, [X], d=10, seed=2,
                       train_kwargs=dict(n_samples=1500, epochs=2500, patience=400, lr=1e-2),
                       max_rounds=5)
    print(f"\n  base_err={res.base_max_error:.4g}  corr_err={res.max_error:.4g}  "
          f"rounds={res.rounds}  |H_off|={res.n_constraints}")
    assert res.converged and res.n_constraints == 0
    assert res.max_error < 0.35 * res.base_max_error, (res.max_error, res.base_max_error)


def _run_all():
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for t in tests:
        t()
        print(f"  PASS  {t.__name__}")
    print(f"\n{len(tests)}/{len(tests)} refine tests passed.")


if __name__ == "__main__":
    _run_all()
