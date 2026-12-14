"""Stage 2b: certified Exp-1 numbers for VanDerPol (eps_C before/after + footprint).

Loads the saved base net N and unfolded N' (ONNX) and the selected region R, builds a box
certificate on N (eps_B per box -> eps_C, worst box), then re-certifies N' on the footprint boxes
only (footprint) and inherits the rest. Also times a FULL re-certification of N' as the cost that
a global change would incur. Saves numerical/results/exp1_vanderpol_cert.json.

Run:  python -u -m numerical.experiments.exp1_certify
"""
from __future__ import annotations

import json
import warnings

import numpy as np

from numerical.models.networks import ReLUNetwork
from numerical.systems.dynamics import get
from numerical.utils.geometry import Box
from numerical.certification.boxcert import build_certificate, footprint_recert

warnings.filterwarnings("ignore")
from numerical.paths import RESULTS as RESULTS
N_DIV = [6, 6]


def main():
    spec = get("VanDerPol")
    with open(f"{RESULTS}/exp1_vanderpol.json") as fh:
        meta = json.load(fh)
    R = [Box(np.array(meta["R_lo"]), np.array(meta["R_hi"]))]
    N = ReLUNetwork.from_onnx(f"{RESULTS}/vanderpol_N.onnx")
    Np = ReLUNetwork.from_onnx(f"{RESULTS}/vanderpol_Nprime.onnx")
    print(f"loaded N (hidden {N.hidden_sizes}) and N' (hidden {Np.hidden_sizes}); R={list(zip(*[meta['R_lo'],meta['R_hi']]))}", flush=True)


    cert = build_certificate(f"{RESULTS}/vanderpol_N.onnx", spec.dyn, spec.domain, N_DIV,
                             f=spec.f, net_eval=N.forward)
    wc = cert["boxes"][cert["worst"]]
    print(f"BASE certificate: {len(cert['boxes'])} boxes | eps_C={cert['eps_C']:.4f} "
          f"worst@[{wc.center[0]:.2f},{wc.center[1]:.2f}] | {cert['solves']} solves in {cert['time']:.0f}s", flush=True)


    fp = footprint_recert(cert, R, f"{RESULTS}/vanderpol_Nprime.onnx", spec.dyn, spec.f, Np.forward)
    print(f"FOOTPRINT (N'): touched {fp['n_touched']}/{fp['n_total']} boxes | "
          f"eps_C {cert['eps_C']:.4f} -> {fp['new_eps_C']:.4f} | re-cert {fp['solves']} solves in {fp['reverify_time']:.0f}s", flush=True)


    full = build_certificate(f"{RESULTS}/vanderpol_Nprime.onnx", spec.dyn, spec.domain, N_DIV,
                             f=spec.f, net_eval=Np.forward)
    print(f"FULL re-cert of N' (what a global update needs): {full['solves']} solves in {full['time']:.0f}s "
          f"| eps_C={full['eps_C']:.4f}", flush=True)

    out = dict(n_div=N_DIV, n_boxes=len(cert["boxes"]),
               eps_C_base=cert["eps_C"], worst_center=wc.center.tolist(),
               eps_C_footprint=fp["new_eps_C"], n_touched=fp["n_touched"],
               base_solves=cert["solves"], base_time=cert["time"],
               footprint_solves=fp["solves"], footprint_time=fp["reverify_time"],
               full_recert_solves=full["solves"], full_recert_time=full["time"],
               eps_C_full=full["eps_C"])
    with open(f"{RESULTS}/exp1_vanderpol_cert.json", "w") as fh:
        json.dump(out, fh, indent=2)
    np.savez(f"{RESULTS}/exp1_vanderpol_cert.npz",
             centers=np.array([b.center for b in cert["boxes"]]),
             radius=cert["boxes"][0].radius,
             eps_B_base=np.array([b.eps_B for b in cert["boxes"]]),
             eps_B_after=np.array([b.eps_B for b in fp["new_boxes"]]))
    print("saved -> numerical/results/exp1_vanderpol_cert.{json,npz}", flush=True)


if __name__ == "__main__":
    main()
