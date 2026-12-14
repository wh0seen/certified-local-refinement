"""The lazy enclosure loop (Algorithm 1, lines 4 to 11), interleaving Train and the MILP Oracle.

Starting from an empty working set, each round trains the adapter against the current
Omega(H_off) and asks the oracle for the worst off-region violation. If some neuron is still on
outside R (mu > 0), the offending feature h_L(y*) is appended to H_off and the loop repeats;
otherwise every neuron is certified off outside R and the correction is exactly local (G2).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import numpy as np

from ..models.adapter import BottleneckAdapter
from ..models.networks import ReLUNetwork
from ..utils.geometry import Box, as_boxes, complement
from .locality import LocalitySet
from .oracle import separation_oracle
from .training import TargetFn, train_adapter


@dataclass
class EnclosureHistory:
    rounds: int = 0
    mu_trace: List[float] = field(default_factory=list)
    train_info: List[Dict[str, float]] = field(default_factory=list)
    converged: bool = False


def lazy_enclosure(
    base: ReLUNetwork,
    adapter: BottleneckAdapter,
    f: TargetFn,
    X: Box,
    R: Sequence[Box],
    loc: LocalitySet,
    *,
    max_rounds: int = 30,
    oracle_tol: float = 1e-6,
    oracle_time_limit: Optional[float] = None,
    train_kwargs: Optional[dict] = None,
    verbose: bool = False,
) -> EnclosureHistory:
    comp = complement(X, as_boxes(R))
    tkw = dict(train_kwargs or {})
    hist = EnclosureHistory()
    for r in range(max_rounds):
        hist.rounds = r + 1
        info = train_adapter(base, adapter, f, as_boxes(R), loc, **tkw)
        hist.train_info.append(info)
        W_down, b_down = adapter.neurons()
        res = separation_oracle(base, W_down, b_down, comp, time_limit=oracle_time_limit)
        hist.mu_trace.append(res.mu)
        if verbose:
            print(f"  round {r+1}: max_err={info['max_error']:.4g}  "
                  f"mu={res.mu:.4g}  |H_off|={len(loc)}")
        if res.mu > oracle_tol:
            loc.add(base.features(res.y_star)[0])
        else:
            hist.converged = True
            break
    return hist
