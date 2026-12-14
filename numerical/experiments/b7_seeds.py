"""B7: seed sensitivity of the flagship refinement. Produces Table D.2.

Seeds must be spaced by at least the restart count: local_refine draws its restart initialisations
as seed, seed+1, ..., seed+restarts-1, so consecutive seeds would share initialisations. Only the
footprint is re-certified, which is the method's own claim and keeps the run affordable.

Run:  python -u -m numerical.experiments.b7_seeds
"""
from __future__ import annotations

import contextlib
import io
import json
import os
import time
import warnings

import numpy as np
import torch

from numerical.certification.boxcert import CertBox, build_certificate, footprint_recert
from numerical.models.networks import ReLUNetwork
from numerical.refinement.refine import local_refine, sampled_max_error
from numerical.systems.dynamics import get
from numerical.utils.geometry import Box

warnings.filterwarnings("ignore")
from numerical.paths import RESULTS as RES
N_DIV = [6, 6]


SEEDS = [0, 10, 20]
D, RESTARTS = 16, 4
TRAIN = dict(n_samples=4000, epochs=1500, patience=300, lr=1e-2, project_every=5)


def export_onnx(net, path, dim):
    seq = net.to_torch().float()
    dummy = torch.randn(1, dim, dtype=torch.float32)
    with contextlib.redirect_stdout(io.StringIO()):
        torch.onnx.export(seq, dummy, path, input_names=["input"], output_names=["output"],
                          dynamic_axes={"input": {0: "b"}, "output": {0: "b"}}, dynamo=False)


def main():
    spec = get("VanDerPol")
    N = ReLUNetwork.from_onnx(f"{RES}/vanderpol_N.onnx")
    meta = json.load(open(f"{RES}/exp1_vanderpol.json"))
    R = Box(np.array(meta["R_lo"]), np.array(meta["R_hi"]))


    cache = f"{RES}/exp1_vanderpol_cert.npz"
    if os.path.exists(cache):
        z = np.load(cache)
        rad = np.asarray(z["radius"])
        boxes = [CertBox(c, rad, float(e)) for c, e in zip(z["centers"], z["eps_B_base"])]
        base = dict(boxes=boxes, eps_C=float(z["eps_B_base"].max()), solves=0, time=0.0)
        print(f"  base: eps_C={base['eps_C']:.4f} (reused stored certificate, "
              f"{len(boxes)} boxes)", flush=True)
    else:
        base = build_certificate(f"{RES}/vanderpol_N.onnx", spec.dyn, spec.domain, N_DIV,
                                 f=spec.f, net_eval=N.forward)
        print(f"  base: eps_C={base['eps_C']:.4f}  ({base['solves']} solves)", flush=True)

    rows = []
    for seed in SEEDS:
        t0 = time.time()
        res = local_refine(N, spec.f, spec.domain, [R], d=D, seed=seed, restarts=RESTARTS,
                           train_kwargs=TRAIN, max_rounds=20, oracle_time_limit=60.0)
        path = f"{RES}/b7_seed{seed}.onnx"
        export_onnx(res.unfolded, path, spec.dim)
        fp = footprint_recert(base, [R], path, spec.dyn, spec.f, res.unfolded.forward)
        eps_R = max(b.eps_B for b in fp["new_boxes"] if b.meets([R]))


        ci = int(np.argmax([b.eps_B for b in base["boxes"]]))
        eps_corner = float(fp["new_boxes"][ci].eps_B)
        rows.append(dict(seed=seed, sampled=float(res.max_error), eps_C=fp["new_eps_C"],
                         eps_corner=eps_corner,
                         eps_on_R=float(eps_R), solves=int(fp["solves"]),
                         rounds=int(res.rounds), converged=bool(res.converged),
                         seconds=round(time.time() - t0, 1)))
        r = rows[-1]
        print(f"  seed {seed}: sampled={r['sampled']:.4f}  corner={r['eps_corner']:.4f}  eps_C={r['eps_C']:.4f}  "
              f"on_R={r['eps_on_R']:.4f}  solves={r['solves']}  rounds={r['rounds']}  "
              f"[{r['seconds']:.0f}s]", flush=True)
        json.dump(rows, open(f"{RES}/b7_seeds.json", "w"), indent=2)

    for k in ["sampled", "eps_corner", "eps_C", "eps_on_R", "solves"]:
        v = np.array([r[k] for r in rows], dtype=float)
        print(f"  {k:10s} mean={v.mean():.4f}  std={v.std(ddof=1):.4f}", flush=True)
    print("saved -> b7_seeds.json", flush=True)


if __name__ == "__main__":
    main()
