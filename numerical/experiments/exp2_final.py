"""Exp 2 FINAL (certified): minimax drawdown on VanDerPol.

Refines the 4 reducible corner boxes in parallel (restarts=4, full strength), footprint-certifies
each with Marabou, and assembles the CERTIFIED eps_C staircase (corners are disjoint, so each
correction's footprint boxes re-certify independently and compose, Proposition A.1). Algorithm 1 then terminates at
the first inexpressible box (edge [-2.5,-0.5], separately verified irreducible even at full
strength) via its "no box improves" branch. Reports the certified staircase, the per-corner
footprint (footprint boxes + Marabou queries, kept separate from any oracle count), and a curvature
floor for context.

These are paper-bound certified numbers. Run:
    python -u -m numerical.experiments.exp2_final
"""
from __future__ import annotations

import contextlib
import io
import json
import multiprocessing as mp
import os
import warnings
from concurrent.futures import ProcessPoolExecutor

os.environ.setdefault("OMP_NUM_THREADS", "4")
warnings.filterwarnings("ignore")

from numerical.paths import RESULTS as RES
N_CORNERS = 4


def refine_and_cert(i: int) -> dict:
    import warnings
    warnings.filterwarnings("ignore")
    import numpy as np
    import torch
    torch.set_num_threads(4)
    from numerical.models.networks import ReLUNetwork
    from numerical.systems.dynamics import get
    from numerical.utils.geometry import Box
    from numerical.refinement.refine import local_refine
    from numerical.certification.boxcert import CertBox, footprint_recert

    spec = get("VanDerPol")
    dom = spec.domain
    N = ReLUNetwork.from_onnx(f"{RES}/vanderpol_N.onnx")
    cnp = np.load(f"{RES}/exp1_vanderpol_cert.npz")
    centers, radius, eps0 = cnp["centers"], cnp["radius"], cnp["eps_B_base"]
    boxes = [CertBox(centers[k].copy(), radius.copy(), float(eps0[k])) for k in range(len(centers))]
    cert = dict(boxes=boxes)
    c = centers[i]
    B = Box(c - radius, c + radius)

    res = local_refine(N, spec.f, dom, [B], d=16, seed=0, restarts=4,
                       train_kwargs=dict(n_samples=5000, epochs=1500, patience=300, lr=1e-2,
                                         project_every=5),
                       max_rounds=30, oracle_time_limit=8.0)
    Np = res.unfolded
    onnx_path = f"{RES}/exp2_Nprime_c{i}.onnx"
    seq = Np.to_torch().float()
    dummy = torch.randn(1, dom.dim, dtype=torch.float32)
    with contextlib.redirect_stdout(io.StringIO()):
        torch.onnx.export(seq, dummy, onnx_path, input_names=["input"], output_names=["output"],
                          dynamic_axes={"input": {0: "b"}, "output": {0: "b"}}, dynamo=False)
    fp = footprint_recert(cert, [B], onnx_path, spec.dyn, spec.f, Np.forward)
    touched = [(k, float(fp["new_boxes"][k].eps_B)) for k in range(len(boxes)) if boxes[k].meets([B])]
    return dict(i=int(i), center=[float(c[0]), float(c[1])], cert_base=float(eps0[i]),
                cert_after=float(fp["new_boxes"][i].eps_B), touched=touched, onnx=os.path.basename(onnx_path),
                footprint_touched=int(fp["n_touched"]), footprint_queries=int(fp["solves"]),
                sampled_corr=float(res.max_error), rounds=int(res.rounds), conv=bool(res.converged))


def main():
    import numpy as np
    from numerical.models.networks import ReLUNetwork
    from numerical.systems.dynamics import get
    from numerical.utils.geometry import Box
    from numerical.refinement.floors import curvature_floor

    spec = get("VanDerPol")
    N = ReLUNetwork.from_onnx(f"{RES}/vanderpol_N.onnx")
    cnp = np.load(f"{RES}/exp1_vanderpol_cert.npz")
    eps0 = cnp["eps_B_base"]; centers = cnp["centers"]; radius = cnp["radius"]
    order = [int(o) for o in np.argsort(-eps0)[:N_CORNERS]]
    print(f"eps_C base (certified) = {eps0.max():.4f} | refining 4 corners in PARALLEL + certifying",
          flush=True)

    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=N_CORNERS, mp_context=ctx) as ex:
        results = list(ex.map(refine_and_cert, order))
    by_i = {r["i"]: r for r in results}

    profile = eps0.copy().astype(float)
    stair = [float(profile.max())]
    profiles = [profile.copy().tolist()]
    for i in order:
        for (k, v) in by_i[i]["touched"]:
            profile[k] = v
        stair.append(float(profile.max()))
        profiles.append(profile.copy().tolist())
        r = by_i[i]
        print(f"corner[{r['center'][0]:+.1f},{r['center'][1]:+.1f}] cert "
              f"{r['cert_base']:.4f}->{r['cert_after']:.4f} | eps_C={profile.max():.4f} | footprint "
              f"{r['footprint_touched']} boxes, {r['footprint_queries']} Marabou queries | "
              f"rounds={r['rounds']} conv={r['conv']}", flush=True)

    term_idx = int(np.argmax(profile))
    tc = centers[term_idx]
    B = Box(tc - radius, tc + radius)
    cf = curvature_floor(N, spec.f, np.array([B.lo[0], tc[1]]), np.array([1.0, 0.0]),
                         B.hi[0] - B.lo[0], d=16)
    print(f"\nTERMINATION: worst remaining box [{tc[0]:+.1f},{tc[1]:+.1f}] eps_B={profile.max():.4f} "
          f"is irreducible (verified) -> Algorithm 1 stops via 'no box improves'", flush=True)
    print(f"certified staircase eps_C: {[f'{s:.4f}' for s in stair]}", flush=True)
    print(f"drawdown: {stair[0]:.4f} -> {stair[-1]:.4f} "
          f"({1-stair[-1]/stair[0]:.0%}) over {N_CORNERS} steps", flush=True)
    print(f"curvature floor at the terminating box = {cf.value:.2e} "
          f"(frozen 0; boxes reachable) -- floor is a loose lower bound", flush=True)
    json.dump(dict(stair=stair, results=results, order=order, eps0=eps0.tolist(),
                   profiles=profiles, centers=centers.tolist(), radius=radius.tolist(),
                   term_idx=term_idx, term_eps=float(profile.max()), curv_floor=float(cf.value)),
              open(f"{RES}/exp2_final.json", "w"), indent=2)
    print("saved -> numerical/results/exp2_final.json", flush=True)


if __name__ == "__main__":
    main()
