"""C2: a global fine-tune with an explicit locality penalty, swept over the penalty weight.

The residual off R shrinks but never reaches zero, so every box needs re-certification at every
weight. Produces Table D.7 and the penalised row of Table 1.

Run:  python -u -m numerical.experiments.c2_penalised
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
from numerical.utils.geometry import Box, complement
from numerical.refinement.training import sample_region
from numerical.certification.boxcert import build_certificate

warnings.filterwarnings("ignore")
from numerical.paths import RESULTS as RES
N_DIV = [6, 6]
LAMBDAS = [0.1, 1.0, 10.0, 100.0]


def export_onnx(net, path, dim):
    seq = net.to_torch().float()
    dummy = torch.randn(1, dim, dtype=torch.float32)
    with contextlib.redirect_stdout(io.StringIO()):
        torch.onnx.export(seq, dummy, path, input_names=["input"], output_names=["output"],
                          dynamic_axes={"input": {0: "b"}, "output": {0: "b"}}, dynamo=False)


def finetune_penalised(seq, base_seq, spec, R, off, lam, steps=1000, lr=1e-3):
    rng = np.random.default_rng(0)
    XR = torch.tensor(sample_region([R], 2000, rng), dtype=torch.float64)
    XD = torch.tensor(sample_region([spec.domain], 2000, rng), dtype=torch.float64)
    XO = torch.tensor(sample_region(off, 2000, rng), dtype=torch.float64)
    YR = torch.tensor(spec.f(XR.numpy()), dtype=torch.float64)
    YD = torch.tensor(spec.f(XD.numpy()), dtype=torch.float64)
    with torch.no_grad():
        NO = base_seq(XO)
    opt = torch.optim.Adam(seq.parameters(), lr=lr)
    for _ in range(steps):
        eR = torch.max(torch.abs(seq(XR) - YR), dim=1).values
        eD = torch.max(torch.abs(seq(XD) - YD), dim=1).values
        drift = torch.max(torch.abs(seq(XO) - NO), dim=1).values
        loss = eR.mean() + eD.mean() + lam * drift.mean()
        opt.zero_grad(); loss.backward(); opt.step()
    return seq


def main():
    spec = get("VanDerPol")
    N = ReLUNetwork.from_onnx(f"{RES}/vanderpol_N.onnx")
    base_seq = N.to_torch(dtype=torch.float64)
    for p in base_seq.parameters():
        p.requires_grad_(False)
    cnp = np.load(f"{RES}/exp1_vanderpol_cert.npz")
    base_eps, centers, radius = cnp["eps_B_base"], cnp["centers"], np.asarray(cnp["radius"])
    meta = json.load(open(f"{RES}/exp1_vanderpol.json"))
    R = Box(np.array(meta["R_lo"]), np.array(meta["R_hi"]))
    off = complement(spec.domain, [R])
    Rmask = np.all((centers - radius <= R.hi + 1e-9) & (centers + radius >= R.lo - 1e-9), axis=1)
    Xo = sample_region(off, 8000, np.random.default_rng(1))

    rows = []
    for lam in LAMBDAS:
        seq = N.to_torch(dtype=torch.float64)
        for p in seq.parameters():
            p.requires_grad_(True)
        finetune_penalised(seq, base_seq, spec, R, off, lam)
        Nb = ReLUNetwork.from_torch(seq)
        path = f"{RES}/c2_lam{lam}.onnx"
        export_onnx(Nb, path, spec.dim)
        cert = build_certificate(path, spec.dyn, spec.domain, N_DIV, f=spec.f, net_eval=Nb.forward)
        nc = np.array([b.center for b in cert["boxes"]])
        order = [int(np.argmin(np.abs(nc - c).sum(1))) for c in centers]
        new_eps = np.array([cert["boxes"][o].eps_B for o in order])
        resid = float(np.max(np.abs(Nb.forward(Xo) - N.forward(Xo))))
        rows.append(dict(lam=lam, eps_C=float(new_eps.max()), eps_on_R=float(new_eps[Rmask].max()),
                         residual_offR=resid,
                         boxes_changed_offR=int(np.sum((np.abs(new_eps - base_eps) > 1e-6) & ~Rmask)),
                         boxes_worse_offR=int(np.sum((new_eps > base_eps + 1e-3) & ~Rmask)),
                         queries=int(cert["solves"])))
        r = rows[-1]
        print(f"  lambda={lam:6.1f}  eps_C={r['eps_C']:.3f}  on_R={r['eps_on_R']:.3f}  "
              f"residual={r['residual_offR']:.4f}  off-R changed={r['boxes_changed_offR']}/32  "
              f"worse={r['boxes_worse_offR']}  queries={r['queries']}", flush=True)
        json.dump(rows, open(f"{RES}/c2_penalised.json", "w"), indent=2)
    print("saved -> c2_penalised.json", flush=True)


if __name__ == "__main__":
    main()
