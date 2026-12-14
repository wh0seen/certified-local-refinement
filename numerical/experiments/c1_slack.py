"""C1: how much of each certified bound is certifier slack rather than error.

Reports the sampled sup-error beside eps_B for every box, and re-certifies the worst box at a
larger split budget. Produces Table D.3 and the certifier-only row of Table 1.

Run:  python -u -m numerical.experiments.c1_slack [--hard]
"""
from __future__ import annotations

import json
import sys
import time
import warnings

import numpy as np

from numerical.models.networks import ReLUNetwork
from numerical.systems.dynamics import get
from numerical.utils.geometry import Box
from numerical.certification.boxcert import BoxCertifier, _box_hi

warnings.filterwarnings("ignore")
from numerical.paths import RESULTS as RES


def sampled_sup(f, net, center, radius, n=200_000, seed=0):
    """Sampled sup-error of the base network on one box (a lower bound on the true sup)."""
    rng = np.random.default_rng(seed)
    X = rng.uniform(center - radius, center + radius, size=(n, len(center)))
    return float(np.max(np.abs(f(X) - net.forward(X))))


def certify_box_at(cert: BoxCertifier, center, radius, eps, split_cap):
    """certify_box with an explicit split cap (certify_box itself does not thread it through)."""
    return all(cert.certify_region(center, radius, j, eps, split_cap=split_cap)
               for j in range(cert.dyn.output_dim))


def box_bound_at(cert, center, radius, hi, split_cap, steps, lo=0.0):
    if not certify_box_at(cert, center, radius, hi, split_cap):
        return None
    for _ in range(steps):
        mid = 0.5 * (lo + hi)
        if certify_box_at(cert, center, radius, mid, split_cap):
            hi = mid
        else:
            lo = mid
    return hi


def main():
    hard = "--hard" in sys.argv
    spec = get("VanDerPol")
    N = ReLUNetwork.from_onnx(f"{RES}/vanderpol_N.onnx")
    cnp = np.load(f"{RES}/exp1_vanderpol_cert.npz")
    centers, radius, eps_B = cnp["centers"], np.asarray(cnp["radius"]), cnp["eps_B_base"]


    samp = np.array([sampled_sup(spec.f, N, c, radius) for c in centers])
    slack = eps_B - samp
    worst = int(np.argmax(eps_B))
    print(f"(a) per-box slack over {len(centers)} boxes: "
          f"certified eps_C={eps_B.max():.4f} at box {list(np.round(centers[worst],2))}", flush=True)
    print(f"    worst box: sampled={samp[worst]:.4f}  certified={eps_B[worst]:.4f}  "
          f"slack={slack[worst]:.4f}  ({100*slack[worst]/eps_B[worst]:.0f}% of the bound)", flush=True)
    print(f"    grid-wide: mean slack={slack.mean():.4f}  max={slack.max():.4f}  min={slack.min():.4f}",
          flush=True)
    json.dump(dict(centers=centers.tolist(), eps_B=eps_B.tolist(), sampled=samp.tolist(),
                   slack=slack.tolist(), worst=worst),
              open(f"{RES}/c1_slack.json", "w"), indent=2)
    print("    saved -> c1_slack.json", flush=True)

    if not hard:
        return


    cert = BoxCertifier(f"{RES}/vanderpol_N.onnx", spec.dyn)
    c, r = centers[worst], radius
    hi = _box_hi(N.forward, spec.f, c, r, 1.6, 0.03)
    t0 = time.time()
    eb = box_bound_at(cert, c, r, hi, split_cap=3000, steps=12)
    dt = time.time() - t0
    print(f"(b) certifier-only on the worst box: eps_B {eps_B[worst]:.4f} -> "
          f"{eb if eb is None else round(eb,4)}  ({cert.solves} queries, {dt:.0f}s, "
          f"split_cap=3000, 12 bisection steps)", flush=True)
    new_eps = eps_B.copy()
    if eb is not None:
        new_eps[worst] = eb
    print(f"    resulting eps_C = {new_eps.max():.4f} (was {eps_B.max():.4f})", flush=True)
    json.dump(dict(worst_box=list(map(float, c)), eps_B_before=float(eps_B[worst]),
                   eps_B_after=(None if eb is None else float(eb)),
                   eps_C_before=float(eps_B.max()), eps_C_after=float(new_eps.max()),
                   queries=int(cert.solves), seconds=round(dt, 1),
                   split_cap=3000, bisection_steps=12),
              open(f"{RES}/c1_certify_harder.json", "w"), indent=2)
    print("    saved -> c1_certify_harder.json", flush=True)


if __name__ == "__main__":
    main()
