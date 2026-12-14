"""A2: how optimistic is the reported correctable fraction?

The fraction is measured against the hull of the working set, which sits inside the hull of the
true off-region features, so by monotonicity it is an upper estimate. This enriches the working set
with sampled off-region features and re-measures. Produces Table D.12.

Run:  python -u -m numerical.experiments.a2_reach_gap
"""
from __future__ import annotations

import json
import os
import time
import warnings

import numpy as np
from scipy.optimize import linprog

from numerical.models.networks import ReLUNetwork
from numerical.refinement.refine import local_refine
from numerical.refinement.training import sample_region
from numerical.systems.dynamics import get
from numerical.utils.geometry import Box, complement

warnings.filterwarnings("ignore")
from numerical.paths import RESULTS as RES


def reach_fraction(H: np.ndarray, Hr: np.ndarray, tol: float = 1e-7) -> float:
    """Fraction of test features Hr separable from conv(H): the LP of Appendix B.3, with the
    constraint matrix built once instead of per point."""
    G = np.hstack([H, np.ones((H.shape[0], 1))])
    ub = np.zeros(G.shape[0])
    bounds = [(-1.0, 1.0)] * H.shape[1] + [(None, None)]
    hit = 0
    for h in Hr:
        c = -np.concatenate([h, [1.0]])
        r = linprog(c=c, A_ub=G, b_ub=ub, bounds=bounds, method="highs")
        if not r.success:
            raise RuntimeError(f"reach LP failed: {r.message}")
        if -r.fun > tol:
            hit += 1
    return hit / len(Hr)


def main():
    spec = get("VanDerPol")
    N = ReLUNetwork.from_onnx(f"{RES}/vanderpol_N.onnx")
    meta = json.load(open(f"{RES}/exp1_vanderpol.json"))
    R = Box(np.array(meta["R_lo"]), np.array(meta["R_hi"]))
    rng = np.random.default_rng(0)

    cache = f"{RES}/a2_working_set.npy"
    if os.path.exists(cache):
        H_work = np.load(cache)
        print(f"  reusing cached working set: |H_off| = {len(H_work)}", flush=True)
    else:
        print("re-running the flagship refinement to recover its working set ...", flush=True)
        res = local_refine(N, spec.f, spec.domain, [R], d=16, seed=0, restarts=4,
                           train_kwargs=dict(n_samples=4000, epochs=1500, patience=300, lr=1e-2,
                                             project_every=5),
                           max_rounds=20, oracle_time_limit=60.0)
        H_work = np.asarray(res.loc.H)
        np.save(cache, H_work)
        print(f"  working set: |H_off| = {len(H_work)}  converged={res.converged}", flush=True)


    Hr = N.features(rng.uniform(R.lo, R.hi, size=(2000, spec.dim)))
    off = complement(spec.domain, [R])
    pool = N.features(sample_region(off, 50_000, np.random.default_rng(1)))

    rows = []
    for k in [0, 500, 5_000, 50_000]:
        H = H_work if k == 0 else np.vstack([H_work, pool[:k]])
        t0 = time.time()
        fr = reach_fraction(H, Hr)
        rows.append(dict(n_features=int(H.shape[0]), added=k, reach=fr,
                         seconds=round(time.time() - t0, 1)))
        label = "working set" if k == 0 else f"working set + {k:,} sampled"
        print(f"  {label:32s} |H|={H.shape[0]:6d}  reach={fr:.4f}  [{time.time()-t0:.0f}s]",
              flush=True)
    json.dump(rows, open(f"{RES}/a2_reach_gap.json", "w"), indent=2)
    print("saved -> a2_reach_gap.json", flush=True)


if __name__ == "__main__":
    main()
