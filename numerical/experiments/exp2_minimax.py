"""Exp 2 de-risk (fast, parallel): minimax drawdown on VanDerPol, sampled staircase.

The top-K worst boxes are refined INDEPENDENTLY on N (disjoint corrections compose, Proposition A.1), so the
refinements are embarrassingly parallel: each runs in its own process. The eps_C staircase is built
from SAMPLED errors (a diagnostic, never a paper result), with no per-step Marabou certification
(that is ~10 min/box on the corrected network). For each box we record the sampled reduction, the
reach fraction, and the achievability floor phi(B), to see whether the staircase bottoms AT the
floor (a frozen wall) or ABOVE it (expressibility). The final Exp 2 certifies the endpoint properly.

Run:  python -u -m numerical.experiments.exp2_minimax
"""
from __future__ import annotations

import json
import multiprocessing as mp
import os
import warnings
from concurrent.futures import ProcessPoolExecutor

os.environ.setdefault("OMP_NUM_THREADS", "2")
warnings.filterwarnings("ignore")

from numerical.paths import RESULTS as RES
K = 6


def refine_box(i: int) -> dict:
    """Refine box i on N (R = the box) and return sampled metrics. Runs in its own process."""
    import warnings
    warnings.filterwarnings("ignore")
    import numpy as np
    import torch
    torch.set_num_threads(2)
    from numerical.models.networks import ReLUNetwork
    from numerical.systems.dynamics import get
    from numerical.utils.geometry import Box
    from numerical.refinement.refine import local_refine
    from numerical.refinement.floors import frozen_point_floor, curvature_floor

    spec = get("VanDerPol")
    dom = spec.domain
    N = ReLUNetwork.from_onnx(f"{RES}/vanderpol_N.onnx")
    cnp = np.load(f"{RES}/exp1_vanderpol_cert.npz")
    c = cnp["centers"][i]
    radius = cnp["radius"]
    B = Box(c - radius, c + radius)

    sbase = float(np.max(np.abs(spec.f(B.grid(25)) - N.forward(B.grid(25)))))
    res = local_refine(N, spec.f, dom, [B], d=16, seed=0, restarts=3,
                       train_kwargs=dict(n_samples=4000, epochs=1000, patience=200, lr=1e-2,
                                         project_every=5),
                       max_rounds=20, oracle_time_limit=8.0)
    ff = frozen_point_floor(N, spec.f, [B], res.loc, n=500)
    reach = 1.0 - ff.n_frozen / ff.n_samples
    x0 = np.array([B.lo[0], c[1]]); u = np.array([1.0, 0.0]); T = B.hi[0] - B.lo[0]
    cf = curvature_floor(N, spec.f, x0, u, T, d=16)
    return dict(i=int(i), center=[float(c[0]), float(c[1])], cert_base=float(cnp["eps_B_base"][i]),
                sampled_base=sbase, sampled_corr=float(res.max_error), reach=float(reach),
                phi=float(max(ff.value, cf.value)), rounds=int(res.rounds), conv=bool(res.converged))


def main():
    import numpy as np
    cnp = np.load(f"{RES}/exp1_vanderpol_cert.npz")
    eps0 = cnp["eps_B_base"]
    order = [int(o) for o in np.argsort(-eps0)[:K]]
    print(f"eps_C base (certified) = {eps0.max():.3f} | refining top-{K} worst boxes in PARALLEL",
          flush=True)

    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=K, mp_context=ctx) as ex:
        results = list(ex.map(refine_box, order))
    by_i = {r["i"]: r for r in results}

    eps_cur = eps0.copy()
    stair = [float(eps0.max())]
    for i in order:
        r = by_i[i]
        eps_cur[i] = r["sampled_corr"]
        stair.append(float(eps_cur.max()))
        print(f"box[{r['center'][0]:+.1f},{r['center'][1]:+.1f}] sampled "
              f"{r['sampled_base']:.3f}->{r['sampled_corr']:.3f} "
              f"({1-r['sampled_corr']/r['sampled_base']:.0%}) reach={r['reach']:.2f} "
              f"phi={r['phi']:.4f} | eps_C(mixed)={eps_cur.max():.3f} rounds={r['rounds']} "
              f"conv={r['conv']}", flush=True)

    nxt = float(eps0[np.argsort(-eps0)[K]])
    print(f"\nstaircase eps_C (cert base, refined->sampled): {[f'{s:.3f}' for s in stair]}", flush=True)
    print(f"next unrefined certified box = {nxt:.3f} (plateau onset)", flush=True)
    print(f"max phi over refined boxes   = {max(r['phi'] for r in results):.4f}", flush=True)
    json.dump(dict(stair=stair, results=results, order=order, eps0=eps0.tolist(),
                   next_unrefined=nxt), open(f"{RES}/exp2_minimax.json", "w"), indent=2)
    print("saved -> numerical/results/exp2_minimax.json", flush=True)


if __name__ == "__main__":
    main()
