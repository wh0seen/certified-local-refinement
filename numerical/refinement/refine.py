"""``local_refine``: the reusable local-refinement primitive (Sections 5.1-5.4).

Given a frozen base ReLU network N, a target field f, the domain box X, a selected region R
(a box or a finite union of boxes) and a neuron budget d, it builds the off-region enclosure on
demand and trains the bottleneck adapter under it, returning the corrected network both as
(base, adapter) and as a plain unfolded ReLU network ready for a certifier. This is the
system-agnostic core reused across whatever systems the numerical section later picks.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np
import torch

from ..models.adapter import BottleneckAdapter, unfold
from ..models.networks import ReLUNetwork
from ..utils.geometry import Box, as_boxes
from .enclosure import EnclosureHistory, lazy_enclosure
from .locality import LocalitySet
from .training import TargetFn, sample_region


@dataclass
class RefineResult:
    base: ReLUNetwork
    adapter: BottleneckAdapter
    loc: LocalitySet
    unfolded: ReLUNetwork
    max_error: float
    base_max_error: float
    rounds: int
    converged: bool
    history: EnclosureHistory

    @property
    def n_constraints(self) -> int:
        return len(self.loc)


def sampled_max_error(base: ReLUNetwork, adapter: Optional[BottleneckAdapter],
                      f: TargetFn, region: Sequence[Box], n: int = 4000,
                      seed: int = 12345) -> float:
    """max_i || f(x_i) - N'(x_i) ||_inf over fresh samples of the region."""
    rng = np.random.default_rng(seed)
    X = sample_region(region, n, rng)
    out = base.forward(X)
    if adapter is not None:
        out = out + adapter.phi_np(base, X)
    return float(np.max(np.max(np.abs(f(X) - out), axis=1)))


def local_refine(
    base: ReLUNetwork,
    f: TargetFn,
    X: Box,
    R: Sequence[Box],
    d: int,
    *,
    seed: int = 0,
    restarts: int = 1,
    max_rounds: int = 30,
    oracle_tol: float = 1e-6,
    oracle_time_limit: Optional[float] = None,
    train_kwargs: Optional[dict] = None,
    eval_samples: int = 4000,
    verbose: bool = False,
) -> RefineResult:
    """Build the enclosure and fit the adapter under it. With ``restarts > 1`` the whole
    construction is repeated from different seeds and the lowest-error result is kept (the
    training is non-convex, so restarts stabilise the reduction)."""
    R = as_boxes(R)
    base_err = sampled_max_error(base, None, f, R, n=eval_samples)
    best = None
    for k in range(restarts):
        adapter = BottleneckAdapter(base, d=d, seed=seed + k)
        loc = LocalitySet(base.n_L)
        hist = lazy_enclosure(base, adapter, f, X, R, loc,
                              max_rounds=max_rounds, oracle_tol=oracle_tol,
                              oracle_time_limit=oracle_time_limit,
                              train_kwargs=train_kwargs, verbose=verbose)
        corr_err = sampled_max_error(base, adapter, f, R, n=eval_samples)
        if verbose:
            print(f"  restart {k}: corr_err={corr_err:.4f}")
        # A converged restart (locality proved by the oracle) always beats an unconverged one.
        key = (not hist.converged, corr_err)
        if best is None or key < best[0]:
            best = (key, adapter, loc, hist)
    (_, corr_err), adapter, loc, hist = best
    if not hist.converged:
        # No restart proved locality within the round cap: return Phi = 0 (W_up = 0, so M = 0).
        with torch.no_grad():
            adapter.W_up.zero_()
        corr_err = base_err
    return RefineResult(
        base=base, adapter=adapter, loc=loc, unfolded=unfold(base, adapter),
        max_error=corr_err, base_max_error=base_err,
        rounds=hist.rounds, converged=hist.converged, history=hist,
    )
