"""Wall-clock of the Van der Pol construction of Section 6.1 alone (Table D.8).

Re-runs the refinement of `exp1_data.py` (same N, R, d, seed, restarts and training schedule) and
times `local_refine` only, that is the oracle and the training. The construction never sees the
certificate grid, so this one figure is shared by every grid of `r1_grid_sweep.py`. Checks that the
rebuilt N' matches the stored `vanderpol_Nprime.onnx` on a grid of X.

The paper reports the single-thread time (`--threads 1`, the default), run with nothing else on the
machine. It writes `r1_construction_time_1thread.json`; any other thread count writes
`r1_construction_time.json`.

Run:  python -u -m numerical.experiments.r1_construction_time [--threads 1]
"""
from __future__ import annotations

import argparse
import os
import sys


def _threads() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=1)
    return ap.parse_args().threads


THREADS = _threads() if __name__ == "__main__" else 1
if THREADS > 0:
    for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[v] = str(THREADS)

import json
import time
import warnings

import numpy as np
import torch

from numerical.models.networks import ReLUNetwork
from numerical.paths import RESULTS as RES
from numerical.refinement.refine import local_refine
from numerical.systems.dynamics import get
from numerical.utils.geometry import Box

warnings.filterwarnings("ignore")


def main():
    if THREADS > 0:
        torch.set_num_threads(THREADS)
        torch.set_num_interop_threads(THREADS)
    spec = get("VanDerPol")
    N = ReLUNetwork.from_onnx(f"{RES}/vanderpol_N.onnx")
    meta = json.load(open(f"{RES}/exp1_vanderpol.json"))
    R = Box(np.array(meta["R_lo"]), np.array(meta["R_hi"]))
    print("torch threads:", torch.get_num_threads(), flush=True)

    t0, c0 = time.time(), time.process_time()
    res = local_refine(N, spec.f, spec.domain, [R], d=16, seed=0, restarts=4,
                       train_kwargs=dict(n_samples=4000, epochs=1500, patience=300, lr=1e-2,
                                         project_every=5),
                       max_rounds=20, oracle_time_limit=8.0)
    sec, cpu = time.time() - t0, time.process_time() - c0

    G = spec.domain.grid(200)
    stored = ReLUNetwork.from_onnx(f"{RES}/vanderpol_Nprime.onnx")
    gap = float(np.max(np.abs(res.unfolded.forward(G) - stored.forward(G))))
    out = dict(construction_sec=sec, cpu_sec=cpu, threads=THREADS, corr_err=float(res.max_error),
               rounds=int(res.rounds), converged=bool(res.converged), max_gap_to_stored_Nprime=gap)
    print(out, flush=True)
    name = "r1_construction_time_1thread.json" if THREADS == 1 else "r1_construction_time.json"
    with open(f"{RES}/{name}", "w") as fh:
        json.dump(out, fh, indent=2)


if __name__ == "__main__":
    sys.exit(main())
