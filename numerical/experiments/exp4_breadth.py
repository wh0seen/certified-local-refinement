"""Exp 4 (appendix breadth): local refinement across the benchmark suite, capped at three dimensions.

For each system we train a [24,24] base net, certify a coarse box grid, place the selected region
R over the worst error region, refine locally, and re-certify the footprint. We report the certified
eps_C before and after, the footprint (boxes re-certified and certifier queries), the sampled reach on
R, and the exact off-R locality residual (zero by construction). Results are saved incrementally to
numerical/results/exp4_breadth.json so a partial sweep is still usable.

Run:  python -u -m numerical.experiments.exp4_breadth
"""
from __future__ import annotations

import contextlib
import io
import json
import time
import warnings

import numpy as np
import torch

from certified_neural_approximations import dynamics as dyn_mod
from certified_neural_approximations.train_nn import train_nn
from numerical.models.networks import ReLUNetwork
from numerical.systems.dynamics import wrap
from numerical.utils.geometry import Box, complement
from numerical.refinement.refine import local_refine
from numerical.refinement.training import sample_region
from numerical.certification.boxcert import build_certificate, footprint_recert

warnings.filterwarnings("ignore")
from numerical.paths import RESULTS as RES


SYSTEMS = [("JetEngine", [5, 5]), ("Exponential", [5, 5]), ("Sine2D", [5, 5]),
           ("SteamGovernor", [3, 3, 3]), ("VortexShedding3D", [3, 3, 3])]


def export_onnx(net, path, dim):
    seq = net.to_torch().float()
    dummy = torch.randn(1, dim, dtype=torch.float32)
    with contextlib.redirect_stdout(io.StringIO()):
        torch.onnx.export(seq, dummy, path, input_names=["input"], output_names=["output"],
                          dynamic_axes={"input": {0: "b"}, "output": {0: "b"}}, dynamo=False)


def run_system(cls, ndiv):
    dyn = getattr(dyn_mod, cls)(); dyn.hidden_sizes = [24, 24]
    spec = wrap(dyn)
    dom = spec.domain
    t0 = time.time()
    torch.manual_seed(0)
    with contextlib.redirect_stdout(io.StringIO()):
        net = ReLUNetwork.from_torch(train_nn(dynamics_model=dyn, num_epochs=4000))

    rng = np.random.default_rng(0)
    Xs = rng.uniform(dom.lo, dom.hi, size=(40000, dom.dim))
    e = np.max(np.abs(spec.f(Xs) - net.forward(Xs)), axis=1)
    peak = Xs[int(np.argmax(e))]
    half = 0.35 * dom.radius
    R = Box(np.maximum(peak - half, dom.lo), np.minimum(peak + half, dom.hi))

    npath = f"{RES}/exp4_{spec.name}_N.onnx"
    export_onnx(net, npath, dom.dim)
    cert = build_certificate(npath, spec.dyn, dom, ndiv, f=spec.f, net_eval=net.forward)
    eps_before = float(cert["eps_C"])

    res = local_refine(net, spec.f, dom, [R], d=16, seed=0, restarts=3,
                       train_kwargs=dict(n_samples=4000, epochs=1500, patience=300, lr=1e-2,
                                         project_every=5),
                       max_rounds=20, oracle_time_limit=60.0)
    Np = res.unfolded
    nppath = f"{RES}/exp4_{spec.name}_Nprime.onnx"
    export_onnx(Np, nppath, dom.dim)
    fp = footprint_recert(cert, [R], nppath, spec.dyn, spec.f, Np.forward)

    off = complement(dom, [R])
    off_pts = sample_region(off, 4000, np.random.default_rng(1))
    resid = float(np.max(np.abs(res.adapter.phi_np(net, off_pts))))
    Hr = net.features(rng.uniform(R.lo, R.hi, size=(1000, dom.dim)))
    reach = float(np.mean([res.loc.reachable(Hr[i])[0] for i in range(len(Hr))]))


    if dom.dim == 2:
        np.savez(f"{RES}/exp4_{spec.name}_map.npz",
                 centers=np.array([b.center for b in cert["boxes"]]),
                 radius=np.asarray(cert["boxes"][0].radius),
                 eps_before=np.array([b.eps_B for b in cert["boxes"]]),
                 eps_after=np.array([b.eps_B for b in fp["new_boxes"]]),
                 R_lo=R.lo, R_hi=R.hi, dom_lo=dom.lo, dom_hi=dom.hi)

    return dict(system=spec.name, n=int(dom.dim), n_boxes=len(cert["boxes"]),
                eps_before=eps_before, eps_after=float(fp["new_eps_C"]),
                footprint_boxes=int(fp["n_touched"]), queries=int(fp["solves"]),
                reach_sampled=reach, residual_offR=resid,
                base_err=float(res.base_max_error), corr_err=float(res.max_error),
                converged=bool(res.converged), time_s=round(time.time() - t0, 1))


def main():
    out_path = f"{RES}/exp4_breadth.json"
    results = []
    for cls, ndiv in SYSTEMS:
        try:
            r = run_system(cls, ndiv)
            results.append(r)
            print(f"{r['system']:18s} {r['n']}D | eps_C {r['eps_before']:.3f}->{r['eps_after']:.3f} "
                  f"| footprint {r['footprint_boxes']}/{r['n_boxes']} boxes, {r['queries']} queries "
                  f"| reach {r['reach_sampled']:.2f} | resid {r['residual_offR']:.1e} "
                  f"| {r['time_s']:.0f}s", flush=True)
        except Exception as ex:
            print(f"{cls}: FAILED {type(ex).__name__}: {ex}", flush=True)
            results.append(dict(system=cls, error=f"{type(ex).__name__}: {ex}"))
        json.dump(results, open(out_path, "w"), indent=2)
    print(f"saved -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
