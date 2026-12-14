"""Exp 5 baselines: global fine-tune and last-layer-only, against the local refinement of Exp 1,
on Van der Pol's corner region R. Each baseline changes the network globally, so EVERY box must be
re-certified (no inheritance); we measure the certified eps_C, the re-cert cost, and regressions
(off-R boxes whose certified eps_B increases). Local refinement (Exp 1) re-certifies 4 boxes with 0
regression -- this quantifies A4.

Run:  python -u -m numerical.experiments.exp5_baselines
"""
from __future__ import annotations

import contextlib
import io
import json
import warnings

import numpy as np
import torch

from numerical.models.networks import ReLUNetwork
from numerical.systems.dynamics import get
from numerical.utils.geometry import Box
from numerical.refinement.training import sample_region
from numerical.certification.boxcert import build_certificate

warnings.filterwarnings("ignore")
from numerical.paths import RESULTS as RES
N_DIV = [6, 6]


def export_onnx(net, path, dim):
    seq = net.to_torch().float()
    dummy = torch.randn(1, dim, dtype=torch.float32)
    with contextlib.redirect_stdout(io.StringIO()):
        torch.onnx.export(seq, dummy, path, input_names=["input"], output_names=["output"],
                          dynamic_axes={"input": {0: "b"}, "output": {0: "b"}}, dynamo=False)


def finetune(seq, spec, R, dom, params, steps=1000, lr=1e-3):
    """Continue-training baseline: refit f on the whole domain with R up-weighted (its mean error
    counts as much as the whole domain's), giving the correction its best shot at reducing R while
    it shares capacity globally. This is a global change, so the whole certificate must be rebuilt."""
    rng = np.random.default_rng(0)
    XR = torch.tensor(sample_region([R], 2000, rng), dtype=torch.float64)
    XD = torch.tensor(sample_region([dom], 2000, rng), dtype=torch.float64)
    YR = torch.tensor(spec.f(XR.numpy()), dtype=torch.float64)
    YD = torch.tensor(spec.f(XD.numpy()), dtype=torch.float64)
    opt = torch.optim.Adam(params, lr=lr)
    for _ in range(steps):
        eR = torch.max(torch.abs(seq(XR) - YR), dim=1).values
        eD = torch.max(torch.abs(seq(XD) - YD), dim=1).values
        loss = eR.mean() + eD.mean()
        opt.zero_grad(); loss.backward(); opt.step()
    return seq


def main():
    spec = get("VanDerPol")
    N = ReLUNetwork.from_onnx(f"{RES}/vanderpol_N.onnx")
    cnp = np.load(f"{RES}/exp1_vanderpol_cert.npz")
    base_eps = cnp["eps_B_base"]; centers = cnp["centers"]; radius = np.asarray(cnp["radius"])
    meta = json.load(open(f"{RES}/exp1_vanderpol.json"))
    R_lo = np.array(meta["R_lo"]); R_hi = np.array(meta["R_hi"])
    R = Box(R_lo, R_hi)

    Rmask = np.all((centers - radius <= R_hi + 1e-9) & (centers + radius >= R_lo - 1e-9), axis=1)
    print(f"R={list(zip(R_lo, R_hi))} touches {int(Rmask.sum())}/{len(centers)} boxes", flush=True)

    results = {}; perbox = {}
    for name, mode in (("global", "all"), ("lastlayer", "last")):
        seq = N.to_torch(dtype=torch.float64)
        linears = [m for m in seq if isinstance(m, torch.nn.Linear)]
        for p in seq.parameters():
            p.requires_grad_(mode == "all")
        if mode == "last":
            for p in linears[-1].parameters():
                p.requires_grad_(True)
        params = [p for p in seq.parameters() if p.requires_grad]
        finetune(seq, spec, R, spec.domain, params)
        Nb = ReLUNetwork.from_torch(seq)
        path = f"{RES}/exp5_{name}.onnx"
        export_onnx(Nb, path, spec.dim)
        cert = build_certificate(path, spec.dyn, spec.domain, N_DIV, f=spec.f, net_eval=Nb.forward)
        new_centers = np.array([b.center for b in cert["boxes"]])
        order = [int(np.argmin(np.abs(new_centers - c).sum(1))) for c in centers]
        new_eps = np.array([cert["boxes"][o].eps_B for o in order])
        perbox[name] = new_eps
        worse_off = int(np.sum((new_eps > base_eps + 1e-3) & (~Rmask)))
        max_incr = float(np.max((new_eps - base_eps)[~Rmask]))
        eps_R = float(new_eps[Rmask].max())

        Xd = sample_region([spec.domain], 8000, np.random.default_rng(1))
        Xo = Xd[~np.all((Xd >= R_lo) & (Xd <= R_hi), axis=1)]
        loc_res = float(np.max(np.abs(Nb.forward(Xo) - N.forward(Xo))))
        results[name] = dict(eps_C=float(new_eps.max()), eps_R_touched=eps_R,
                             recert_boxes=len(cert["boxes"]), recert_solves=int(cert["solves"]),
                             worse_off_R=worse_off, max_increase_off_R=max_incr,
                             loc_residual_offR_sampled=loc_res)
        print(f"{name}: eps_C={new_eps.max():.3f} (R-boxes {eps_R:.3f}) | re-cert {len(cert['boxes'])} "
              f"boxes / {cert['solves']} solves | off-R worse: {worse_off} boxes, max +{max_incr:.3f} "
              f"| loc.res(off-R,sampled)={loc_res:.3f}", flush=True)

    results["base"] = dict(eps_C=float(base_eps.max()))
    results["local_refine"] = dict(eps_C=0.774, eps_R_touched=0.774, recert_boxes=4, recert_solves=1893,
                                   worse_off_R=0, max_increase_off_R=0.0,
                                   loc_residual_offR_sampled=0.0, note="Exp 1 (base frozen, adapter local)")
    json.dump(results, open(f"{RES}/exp5_baselines.json", "w"), indent=2)
    np.savez(f"{RES}/exp5_baselines.npz", base_eps=base_eps, centers=centers,
             radius=radius, Rmask=Rmask, **perbox)
    print("saved -> exp5_baselines.{json,npz}", flush=True)


if __name__ == "__main__":
    main()
