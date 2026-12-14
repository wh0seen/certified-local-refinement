"""B1 (cold start): the price of exact locality.

Trains the same adapter twice per box, once under the locality projection and once with an empty
locality set so the projection is the identity. Both values are sampled sup-errors. Reported with
the warm start of b1_capacity_warm.py in Table D.4.

Run:  python -u -m numerical.experiments.b1_capacity

The boxes probed are the four corrected in Section 6.2 of the main paper, followed by the box on
which the loop halts.
"""
from __future__ import annotations

import json
import time
import warnings

import numpy as np

from numerical.models.adapter import BottleneckAdapter
from numerical.models.networks import ReLUNetwork
from numerical.refinement.locality import LocalitySet
from numerical.refinement.refine import local_refine, sampled_max_error
from numerical.refinement.training import train_adapter
from numerical.systems.dynamics import get
from numerical.utils.geometry import Box

warnings.filterwarnings("ignore")
from numerical.paths import RESULTS as RES


BOXES = [(-2.5, -2.5), (-2.5, 2.5), (2.5, -2.5), (2.5, 2.5), (-2.5, -0.5)]
D, RESTARTS = 16, 4
TRAIN = dict(n_samples=4000, epochs=1500, patience=300, lr=1e-2, project_every=5)


def unconstrained_best(base, f, R, d, restarts, seed=0):
    """Train the adapter with NO locality constraint: LocalitySet.project is the identity when the
    set is empty, so this is the same optimiser with the projection switched off."""
    best = np.inf
    for k in range(restarts):
        adapter = BottleneckAdapter(base, d=d, seed=seed + k)
        loc = LocalitySet(base.n_L)
        train_adapter(base, adapter, f, [R], loc, seed=seed + k, **TRAIN)
        best = min(best, sampled_max_error(base, adapter, f, [R], n=4000))
    return float(best)


def main():
    spec = get("VanDerPol")
    N = ReLUNetwork.from_onnx(f"{RES}/vanderpol_N.onnx")
    radius = np.array([0.5, 0.5])
    rows = []
    for cx, cy in BOXES:
        c = np.array([cx, cy])
        R = Box(c - radius, c + radius)
        t0 = time.time()
        base_err = sampled_max_error(N, None, spec.f, [R], n=4000)
        res = local_refine(N, spec.f, spec.domain, [R], d=D, seed=0, restarts=RESTARTS,
                           train_kwargs=TRAIN, max_rounds=20, oracle_time_limit=60.0)
        cB = unconstrained_best(N, spec.f, R, D, RESTARTS)
        rows.append(dict(box=[cx, cy], base_sampled=base_err, constrained_sampled=res.max_error,
                         unconstrained_cB=cB, converged=bool(res.converged), rounds=int(res.rounds),
                         seconds=round(time.time() - t0, 1)))
        print(f"  box {str([cx,cy]):14s} base={base_err:.4f}  constrained={res.max_error:.4f}  "
              f"c(B)={cB:.4f}  gap={res.max_error-cB:+.4f}  conv={res.converged}", flush=True)
    json.dump(rows, open(f"{RES}/b1_capacity.json", "w"), indent=2)
    print("saved -> b1_capacity.json", flush=True)


if __name__ == "__main__":
    main()
