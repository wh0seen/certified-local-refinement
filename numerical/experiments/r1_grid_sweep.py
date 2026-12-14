"""The Van der Pol refinement of Section 6.1 certified on finer grids (Tables 2 and D.9).

Same base network N, corrected network N' and region R as `exp1_data.py` (`vanderpol_N.onnx`,
`vanderpol_Nprime.onnx`, `exp1_vanderpol.json`). Only the certificate grid changes: k x k boxes over
[-3,3]^2 for k in GRIDS. The construction of N' does not depend on the grid (it sees R and X \\ R
only), so its cost is a one-off that every grid shares (`r1_construction_time.py`).

For every grid we certify every box on N (the base certificate) and every box on N' (the full
re-certification a global change needs). The footprint re-certification of Section 5.6 runs exactly
the same call, `box_bound` on N' with the same upper bound, on the boxes that intersect R only, so
its cost is the sum over those boxes of the N' records, and the other boxes inherit their base bound.

Per-box jobs are shuffled across a process pool so that load falls evenly on the three costs.
Seconds are summed per-box wall-clock, i.e. single-core time, comparable with Table D.8.

Run:  python -u -m numerical.experiments.r1_grid_sweep [--workers 6] [--grids 6 12 24 48]
      [--nets N Np] [--out path.json]   (--workers 1 gives serial timings; a summary row needs both nets)
"""
from __future__ import annotations

import argparse
import json
import os
import random
import time
import warnings

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import multiprocessing as mp

import numpy as np

warnings.filterwarnings("ignore")
from numerical.paths import RESULTS as RES

OUT = f"{RES}/r1_grid_sweep.json"
NETS = {"N": f"{RES}/vanderpol_N.onnx", "Np": f"{RES}/vanderpol_Nprime.onnx"}

_W = {}


def _init():
    warnings.filterwarnings("ignore")
    from numerical.certification.boxcert import BoxCertifier
    from numerical.models.networks import ReLUNetwork
    from numerical.systems.dynamics import get
    spec = get("VanDerPol")
    _W["spec"] = spec
    _W["cert"] = {t: BoxCertifier(p, spec.dyn) for t, p in NETS.items()}
    _W["eval"] = {t: ReLUNetwork.from_onnx(p).forward for t, p in NETS.items()}


def _job(job):
    from numerical.certification.boxcert import _box_hi
    tag, k, i, c, r = job
    c, r = np.asarray(c), np.asarray(r)
    spec, cert = _W["spec"], _W["cert"][tag]
    hi = _box_hi(_W["eval"][tag], spec.f, c, r, 1.6, 0.03)   # build_certificate's defaults
    s0, t0, p0 = cert.solves, time.time(), time.process_time()
    eb = cert.box_bound(c, r, hi)
    return dict(tag=tag, k=k, i=i, eps_B=float(eb) if eb is not None else float(hi),
                failed=eb is None, solves=cert.solves - s0,
                sec=time.time() - t0, cpu=time.process_time() - p0)


def summarise(recs, grids, R_lo, R_hi):
    from numerical.certification.boxcert import tile
    from numerical.utils.geometry import Box
    from numerical.systems.dynamics import get
    X = get("VanDerPol").domain
    out = []
    for k in grids:
        centers, radius = tile(X, [k, k])
        meets = np.all((centers - radius <= R_hi + 1e-9) & (centers + radius >= R_lo - 1e-9), axis=1)
        by = {t: {r["i"]: r for r in recs if r["k"] == k and r["tag"] == t} for t in NETS}
        if any(len(by[t]) < len(centers) for t in NETS):
            continue
        n = len(centers)
        eN = np.array([by["N"][i]["eps_B"] for i in range(n)])
        eP = np.array([by["Np"][i]["eps_B"] for i in range(n)])
        eFP = np.where(meets, eP, eN)                    # footprint: re-certified on R, inherited off R
        S = lambda t, idx: int(sum(by[t][i]["solves"] for i in idx))
        T = lambda t, idx: float(sum(by[t][i]["sec"] for i in idx))
        allx, fp = range(n), np.flatnonzero(meets)
        out.append(dict(
            k=k, n_boxes=n, n_touched=int(meets.sum()), side=float(2 * radius[0]),
            eps_C_base=float(eN.max()), worst_base=centers[int(eN.argmax())].tolist(),
            eps_C_footprint=float(eFP.max()), worst_footprint=centers[int(eFP.argmax())].tolist(),
            eps_C_full=float(eP.max()),
            eps_on_R_base=float(eN[meets].max()), eps_on_R_after=float(eP[meets].max()),
            regressions_off_R=0,
            base_solves=S("N", allx), base_sec=T("N", allx),
            footprint_solves=S("Np", fp), footprint_sec=T("Np", fp),
            full_solves=S("Np", allx), full_sec=T("Np", allx),
            failed=int(sum(r["failed"] for t in NETS for r in by[t].values()))))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--grids", type=int, nargs="+", default=[6, 12, 24, 48])
    ap.add_argument("--nets", nargs="+", default=list(NETS), choices=list(NETS))
    ap.add_argument("--out", default=OUT)
    args = ap.parse_args()

    from numerical.certification.boxcert import tile
    from numerical.systems.dynamics import get
    X = get("VanDerPol").domain
    meta = json.load(open(f"{RES}/exp1_vanderpol.json"))
    R_lo, R_hi = np.array(meta["R_lo"]), np.array(meta["R_hi"])

    out = args.out
    state = json.load(open(out)) if os.path.exists(out) else dict(records=[])
    done = {(r["tag"], r["k"], r["i"]) for r in state["records"]}
    jobs = []
    for k in args.grids:
        centers, radius = tile(X, [k, k])
        for t in args.nets:
            for i, c in enumerate(centers):
                if (t, k, i) not in done:
                    jobs.append((t, k, i, c.tolist(), radius.tolist()))
    random.Random(0).shuffle(jobs)
    print(f"{len(jobs)} box jobs ({len(done)} cached) on {args.workers} workers, grids {args.grids}", flush=True)

    t0, last = time.time(), time.time()
    with mp.get_context("fork").Pool(args.workers, initializer=_init) as pool:
        for n, rec in enumerate(pool.imap_unordered(_job, jobs), 1):
            state["records"].append(rec)
            if time.time() - last > 60 or n == len(jobs):
                last = time.time()
                state["summary"] = summarise(state["records"], sorted(set(args.grids)), R_lo, R_hi)
                state["workers"] = args.workers
                json.dump(state, open(out + ".tmp", "w"))
                os.replace(out + ".tmp", out)
                print(f"  {n}/{len(jobs)} jobs, {time.time()-t0:.0f}s wall", flush=True)

    for s in state.get("summary", []):
        print(f"k={s['k']:3d} boxes={s['n_boxes']:5d} touched={s['n_touched']:3d} | "
              f"eps_C base={s['eps_C_base']:.4f} -> footprint {s['eps_C_footprint']:.4f} (full {s['eps_C_full']:.4f}) | "
              f"base {s['base_solves']} q {s['base_sec']:.0f}s | footprint {s['footprint_solves']} q "
              f"{s['footprint_sec']:.0f}s | full {s['full_solves']} q {s['full_sec']:.0f}s | failed {s['failed']}",
              flush=True)
    print(f"saved -> {out}", flush=True)


if __name__ == "__main__":
    main()
