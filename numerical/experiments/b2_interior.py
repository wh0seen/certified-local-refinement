"""B2: the worst interior box of the Van der Pol grid, refined end to end.

Every region corrected elsewhere in the paper touches the domain boundary. This runs the box at
(-0.5,-1.5) and reports the same quantities, with the unconstrained probe of B1. Its row appears in
Table D.4.

Run:  python -u -m numerical.experiments.b2_interior
"""
from __future__ import annotations

import contextlib
import io
import json
import time
import warnings

import numpy as np
import torch

from numerical.certification.boxcert import build_certificate, footprint_recert
from numerical.experiments.a2_reach_gap import reach_fraction
from numerical.models.adapter import BottleneckAdapter
from numerical.models.networks import ReLUNetwork
from numerical.refinement.locality import LocalitySet
from numerical.refinement.refine import local_refine, sampled_max_error
from numerical.refinement.training import train_adapter
from numerical.systems.dynamics import get
from numerical.utils.geometry import Box

warnings.filterwarnings("ignore")
from numerical.paths import RESULTS as RES
N_DIV = [6, 6]
D, RESTARTS = 16, 4
TRAIN = dict(n_samples=4000, epochs=1500, patience=300, lr=1e-2, project_every=5)


INTERIOR = (-0.5, -1.5)
RADIUS = np.array([0.5, 0.5])


def export_onnx(net, path, dim):
    seq = net.to_torch().float()
    dummy = torch.randn(1, dim, dtype=torch.float32)
    with contextlib.redirect_stdout(io.StringIO()):
        torch.onnx.export(seq, dummy, path, input_names=["input"], output_names=["output"],
                          dynamic_axes={"input": {0: "b"}, "output": {0: "b"}}, dynamo=False)


def unconstrained_best(base, f, R, seed=0):
    """Same trainer with the locality projection switched off (empty set -> identity projection)."""
    best = np.inf
    for k in range(RESTARTS):
        adapter = BottleneckAdapter(base, d=D, seed=seed + k)
        train_adapter(base, adapter, f, [R], LocalitySet(base.n_L), seed=seed + k, **TRAIN)
        best = min(best, sampled_max_error(base, adapter, f, [R], n=4000))
    return float(best)


def main():
    spec = get("VanDerPol")
    N = ReLUNetwork.from_onnx(f"{RES}/vanderpol_N.onnx")
    c = np.array(INTERIOR)
    R = Box(c - RADIUS, c + RADIUS)
    print(f"interior box centred at {INTERIOR}, radius {RADIUS.tolist()}", flush=True)

    base = build_certificate(f"{RES}/vanderpol_N.onnx", spec.dyn, spec.domain, N_DIV,
                             f=spec.f, net_eval=N.forward)
    eps_before = max(b.eps_B for b in base["boxes"] if b.meets([R]))
    print(f"  base: eps_C={base['eps_C']:.4f}   worst box meeting R = {eps_before:.4f}", flush=True)

    t0 = time.time()
    res = local_refine(N, spec.f, spec.domain, [R], d=D, seed=0, restarts=RESTARTS,
                       train_kwargs=TRAIN, max_rounds=20, oracle_time_limit=60.0)
    path = f"{RES}/b2_interior.onnx"
    export_onnx(res.unfolded, path, spec.dim)
    fp = footprint_recert(base, [R], path, spec.dyn, spec.f, res.unfolded.forward)
    eps_after = max(b.eps_B for b in fp["new_boxes"] if b.meets([R]))
    base_sampled = sampled_max_error(N, None, spec.f, [R], n=4000)
    rng = np.random.default_rng(0)
    Hr = N.features(rng.uniform(R.lo, R.hi, size=(2000, spec.dim)))
    frac = reach_fraction(np.asarray(res.loc.H), Hr)
    cB = unconstrained_best(N, spec.f, R)

    out = dict(box=list(INTERIOR), eps_before=float(eps_before), eps_after=float(eps_after),
               eps_C_before=base["eps_C"], eps_C_after=fp["new_eps_C"],
               base_sampled=base_sampled, constrained_sampled=float(res.max_error),
               unconstrained_cB=cB, price=float(res.max_error) - cB,
               correctable_fraction=float(frac),
               n_features=int(len(res.loc.H)), rounds=int(res.rounds),
               converged=bool(res.converged), footprint=int(fp["n_touched"]),
               queries=int(fp["solves"]), seconds=round(time.time() - t0, 1))
    json.dump(out, open(f"{RES}/b2_interior.json", "w"), indent=2)
    print(f"  certified   {eps_before:.4f} -> {eps_after:.4f}   "
          f"(eps_C {base['eps_C']:.4f} -> {fp['new_eps_C']:.4f})", flush=True)
    print(f"  sampled     base={base_sampled:.4f}  constrained={res.max_error:.4f}  "
          f"unconstrained c(B)={cB:.4f}  price={out['price']:+.4f}", flush=True)
    print(f"  correctable fraction {frac:.4f}", flush=True)
    print(f"  footprint   {fp['n_touched']} boxes, {fp['solves']} queries; "
          f"|H_off|={out['n_features']}, {res.rounds} rounds, converged={res.converged}", flush=True)
    print("saved -> b2_interior.json", flush=True)


if __name__ == "__main__":
    main()
