"""Hull-enrichment robustness across the higher-dimensional systems.

The enrichment check of Table D.12 enriches the working set on one region and re-measures the correctable fraction,
which stays 1.00, so the upper estimate of Remark B.2 is tight there. One region is thin evidence for a
quantity every results table reports. This repeats the same ladder on the systems of the enclosure
study, where the working hull has the most room to be loose.

The region is the corner region of exp3_lazy, so the working sets are the ones Table D.11 reports.

Run:  python -u -m numerical.experiments.d4_enrichment_suite [System ...]
"""
from __future__ import annotations

import json
import os
import sys
import time
import warnings

import numpy as np

from certified_neural_approximations import dynamics as dyn_mod
from numerical.experiments.a2_reach_gap import reach_fraction
from numerical.models.networks import ReLUNetwork
from numerical.paths import RESULTS as RES
from numerical.refinement.refine import local_refine
from numerical.refinement.training import sample_region
from numerical.systems.dynamics import wrap
from numerical.utils.geometry import Box, complement

warnings.filterwarnings("ignore")
LADDER = [0, 500, 5_000, 50_000]
DEFAULT = ["VortexShedding3D", "VortexShedding4D", "Quadcopter"]


def corner_R(domain: Box, side: float = 1.0) -> Box:
    lo = domain.lo.copy()
    return Box(lo, np.minimum(lo + side, domain.hi))


def working_set(spec, N, R):
    """The delivered working set, cached so the enclosure loop is paid for once per system."""
    cache = f"{RES}/d4_working_set_{spec.name}.npy"
    if os.path.exists(cache):
        H = np.load(cache)
        print(f"  cached working set: |H_off| = {len(H)}", flush=True)
        return H
    t0 = time.time()
    res = local_refine(N, spec.f, spec.domain, [R], d=16, seed=0, restarts=1,
                       train_kwargs=dict(n_samples=4000, epochs=1000, patience=200, lr=1e-2,
                                         project_every=5),
                       max_rounds=20, oracle_time_limit=60.0)
    H = np.asarray(res.loc.H)
    np.save(cache, H)
    print(f"  working set: |H_off| = {len(H)}  rounds={res.rounds}  "
          f"converged={res.converged}  [{time.time()-t0:.0f}s]", flush=True)
    return H


def run(cls):
    dyn = getattr(dyn_mod, cls)(); dyn.hidden_sizes = [24, 24]
    spec = wrap(dyn)
    onnx = f"{RES}/exp3_{spec.name}.onnx"
    if not os.path.exists(onnx):
        onnx = f"{RES}/vanderpol_N.onnx"
    N = ReLUNetwork.from_onnx(onnx)
    R = corner_R(spec.domain)
    print(f"\n=== {spec.name} ({spec.dim}D) ===", flush=True)

    H_work = working_set(spec, N, R)
    rng = np.random.default_rng(0)
    Hr = N.features(rng.uniform(R.lo, R.hi, size=(2000, spec.dim)))
    off = complement(spec.domain, [R])
    pool = N.features(sample_region(off, max(LADDER), np.random.default_rng(1)))

    rows = []
    for k in LADDER:
        H = H_work if k == 0 else np.vstack([H_work, pool[:k]])
        t0 = time.time()
        fr = reach_fraction(H, Hr)
        secs = time.time() - t0
        rows.append(dict(n_features=int(H.shape[0]), added=k, reach=fr, seconds=round(secs, 1)))
        label = "working set" if k == 0 else f"working set + {k:,} sampled"
        print(f"  {label:32s} |H|={H.shape[0]:6d}  reach={fr:.4f}  [{secs:.0f}s]", flush=True)

    out = dict(system=spec.name, dim=int(spec.dim), n_working=int(len(H_work)), rows=rows)
    json.dump(out, open(f"{RES}/d4_enrichment_{spec.name}.json", "w"), indent=2)
    drop = rows[0]["reach"] - rows[-1]["reach"]
    print(f"  reach {rows[0]['reach']:.4f} -> {rows[-1]['reach']:.4f} "
          f"({'unchanged' if drop == 0 else f'DROP of {drop:.4f}'})", flush=True)
    return out


def main():
    systems = sys.argv[1:] or DEFAULT
    for cls in systems:
        run(cls)
    print("\nall systems done", flush=True)


if __name__ == "__main__":
    main()
