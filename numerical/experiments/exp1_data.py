"""Stage 1 data for Exp 1 (walkthrough) on JetEngine + the full-floor predictor validation.

Generates and saves (numerical/results/exp1_vanderpol.*):
  - base error field, corrected error field, correction magnitude field (fine grid, for heatmaps);
  - the reach map inside R (reachable vs frozen), via the exact enclosure the method builds;
  - the enclosure/training trace (max error on R, oracle mu, |H_off| per round);
  - the achievability floor phi(B) = max(frozen, curvature) and corr_err (predictor check);
  - reproducibility of the reduction across refine seeds;
  - ONNX exports of N and the unfolded N' (for the Marabou certifier in Stage 2).

Run:  python -u -m numerical.experiments.exp1_data
"""
from __future__ import annotations

import contextlib
import io
import json
import os
import warnings

import numpy as np
import torch

from certified_neural_approximations.train_nn import train_nn
from numerical.models.networks import ReLUNetwork
from numerical.models.adapter import unfold
from numerical.systems.dynamics import get
from numerical.utils.geometry import Box, complement
from numerical.refinement.refine import local_refine, sampled_max_error
from numerical.refinement.floors import frozen_point_floor, curvature_floor
from numerical.experiments.provenance import CONFIG, save as save_provenance

warnings.filterwarnings("ignore")
from numerical.paths import RESULTS as RESULTS
os.makedirs(RESULTS, exist_ok=True)


def train_base(dyn, epochs, seed=0):
    torch.manual_seed(seed)
    with contextlib.redirect_stdout(io.StringIO()):
        model = train_nn(dynamics_model=dyn, num_epochs=epochs)
    return ReLUNetwork.from_torch(model)


def field(fn, domain, res):
    G = domain.grid(res)
    return G, fn(G)


def export_onnx(net: ReLUNetwork, path, dim):
    seq = net.to_torch().float()
    dummy = torch.randn(1, dim, dtype=torch.float32)
    with contextlib.redirect_stdout(io.StringIO()):
        torch.onnx.export(seq, dummy, path, input_names=["input"], output_names=["output"],
                          dynamic_axes={"input": {0: "b"}, "output": {0: "b"}}, dynamo=False)


def main():
    spec = get("VanDerPol")
    spec.dyn.hidden_sizes = spec.hidden_sizes = [24, 24]
    dom = spec.domain
    print(f"VanDerPol domain={list(zip(dom.lo,dom.hi))} arch={spec.hidden_sizes}", flush=True)

    net = train_base(spec.dyn, epochs=4000, seed=0)
    G200, e_base = field(lambda X: np.max(np.abs(spec.f(X) - net.forward(X)), axis=1), dom, 200)
    peak = G200[int(np.argmax(e_base))]
    print(f"base: n_L={net.n_L} err max={e_base.max():.4f} mean={e_base.mean():.4f} peak@{peak}", flush=True)


    half = 0.35 * dom.radius
    R = Box(np.maximum(peak - half, dom.lo), np.minimum(peak + half, dom.hi))
    print(f"R = {list(zip(R.lo, R.hi))}", flush=True)


    res = local_refine(net, spec.f, dom, [R], d=16, seed=0, restarts=4, verbose=True,
                       train_kwargs=dict(n_samples=4000, epochs=1500, patience=300, lr=1e-2,
                                         project_every=5),
                       max_rounds=20, oracle_time_limit=8.0)
    Np = res.unfolded
    print(f"refine: base_err={res.base_max_error:.4f} corr_err={res.max_error:.4f} "
          f"red={1-res.max_error/res.base_max_error:.0%} converged={res.converged} "
          f"rounds={res.rounds} |Hoff|={res.n_constraints}", flush=True)


    e_corr = np.max(np.abs(spec.f(G200) - Np.forward(G200)), axis=1)
    phi_mag = np.max(np.abs(res.adapter.phi_np(net, G200)), axis=1)


    off = complement(dom, [R])
    from numerical.refinement.training import sample_region
    off_pts = sample_region(off, 4000, np.random.default_rng(1))
    loc_resid = float(np.max(np.abs(res.adapter.phi_np(net, off_pts))))
    print(f"locality residual off R = {loc_resid:.2e}", flush=True)


    reach_res = 120
    Gr = R.grid(reach_res)
    Hr = net.features(Gr)
    reach_mask = np.array([res.loc.reachable(Hr[i])[0] for i in range(len(Gr))])
    print(f"reach inside R: {reach_mask.mean():.2f} of {len(Gr)} pts", flush=True)


    mu_trace = res.history.mu_trace
    err_trace = [info["max_error"] for info in res.history.train_info]
    hoff_trace = np.cumsum([1 if m > 1e-6 else 0 for m in [0.0] + mu_trace[:-1]]).tolist()


    ff = frozen_point_floor(net, spec.f, [R], res.loc, n=3000)

    x0 = np.array([R.lo[0], peak[1]]); u = np.array([1.0, 0.0]); T = R.hi[0] - R.lo[0]
    cf = curvature_floor(net, spec.f, x0, u, T, d=16)
    phiB = max(ff.value, cf.value)
    print(f"floors: frozen={ff.value:.4f} curvature={cf.value:.4f} (kappa={cf.kappa:.2f} r={cf.r}) "
          f"-> phi(B)={phiB:.4f} | corr_err={res.max_error:.4f} | corr>=phi? {res.max_error>=phiB-1e-6}", flush=True)


    export_onnx(net, f"{RESULTS}/vanderpol_N.onnx", dom.dim)
    export_onnx(Np, f"{RESULTS}/vanderpol_Nprime.onnx", dom.dim)
    np.savez(f"{RESULTS}/exp1_vanderpol.npz",
             grid=G200, e_base=e_base, e_corr=e_corr, phi_mag=phi_mag,
             R_lo=R.lo, R_hi=R.hi, peak=peak,
             reach_grid=Gr, reach_mask=reach_mask,
             mu_trace=np.array(mu_trace), err_trace=np.array(err_trace), hoff_trace=np.array(hoff_trace))
    summary = dict(system="VanDerPol", n_L=int(net.n_L), base_err=float(res.base_max_error),
                   corr_err=float(res.max_error), reduction=float(1-res.max_error/res.base_max_error),
                   converged=bool(res.converged), rounds=int(res.rounds), n_constraints=int(res.n_constraints),
                   locality_residual=loc_resid, reach_frac_in_R=float(reach_mask.mean()),
                   frozen_floor=float(ff.value), curvature_floor=float(cf.value), kappa=float(cf.kappa),
                   pieces_r=int(cf.r), phi_B=float(phiB), R_lo=R.lo.tolist(), R_hi=R.hi.tolist())
    with open(f"{RESULTS}/exp1_vanderpol.json", "w") as fh:
        json.dump(summary, fh, indent=2)
    save_provenance(f"{RESULTS}/exp1_provenance.json", CONFIG)
    print("saved -> numerical/results/exp1_vanderpol.{npz,json} + vanderpol_N{,prime}.onnx "
          "+ exp1_provenance.json", flush=True)


if __name__ == "__main__":
    main()
