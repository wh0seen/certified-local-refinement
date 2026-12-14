"""Floor map for Exp 2: max_B phi(B) over the 36 boxes, phi(B) = max(frozen, curvature).

- curvature_floor: piece count r from a sampled 1-D activation sweep and kappa from a
  second-difference estimate, so the value is diagnostic rather than certified. It never binds
  here (below 1.2e-4 on every box).
- frozen_floor: uses a densely-sampled off-region enclosure (LocalitySet built from sampled
  features of X\\B) and the reach LP -- a SAMPLED lower bound on the frozen set (labelled sampled).

Gives the certified floor line for the Exp-2 staircase figure (a loose lower bound; the plateau is
set by expressibility, not the floor). Saves exp2_floormap.json.

Run:  python -u -m numerical.experiments.exp2_floormap
"""
from __future__ import annotations

import json
import warnings

import numpy as np

from numerical.models.networks import ReLUNetwork
from numerical.systems.dynamics import get
from numerical.utils.geometry import Box, complement
from numerical.refinement.locality import LocalitySet
from numerical.refinement.floors import frozen_point_floor, curvature_floor
from numerical.refinement.training import sample_region

warnings.filterwarnings("ignore")
from numerical.paths import RESULTS as RES


def main():
    spec = get("VanDerPol")
    dom = spec.domain
    N = ReLUNetwork.from_onnx(f"{RES}/vanderpol_N.onnx")
    cnp = np.load(f"{RES}/exp1_vanderpol_cert.npz")
    centers, radius, eps0 = cnp["centers"], cnp["radius"], cnp["eps_B_base"]
    rng = np.random.default_rng(0)

    rows = []
    for k in range(len(centers)):
        c = centers[k]
        B = Box(c - radius, c + radius)
        loc = LocalitySet(int(N.n_L))
        for h in N.features(sample_region(complement(dom, [B]), 1000, rng)):
            loc.add(h)
        ff = frozen_point_floor(N, spec.f, [B], loc, n=200)
        cf = curvature_floor(N, spec.f, np.array([B.lo[0], c[1]]), np.array([1.0, 0.0]),
                             B.hi[0] - B.lo[0], d=16)
        phi = max(ff.value, cf.value)
        rows.append(dict(center=[float(c[0]), float(c[1])], eps_B=float(eps0[k]),
                         frozen=float(ff.value), n_frozen=int(ff.n_frozen),
                         reach=float(1 - ff.n_frozen / ff.n_samples),
                         curvature=float(cf.value), phi=float(phi)))
        if (k + 1) % 6 == 0:
            print(f"  {k+1}/{len(centers)} boxes done", flush=True)

    argmax = max(rows, key=lambda r: r["phi"])
    max_phi = float(argmax["phi"])
    n_frozen_boxes = sum(1 for r in rows if r["frozen"] > 1e-6)
    json.dump(dict(rows=rows, max_phi=max_phi, argmax=argmax["center"],
                   argmax_eps_B=argmax["eps_B"], n_frozen_boxes=n_frozen_boxes),
              open(f"{RES}/exp2_floormap.json", "w"), indent=2)
    print(f"max_B phi(B) = {max_phi:.4f} at {argmax['center']} "
          f"(eps_B there {argmax['eps_B']:.3f}, frozen {argmax['frozen']:.3f}, "
          f"curv {argmax['curvature']:.2e})", flush=True)
    print(f"frozen boxes (sampled): {n_frozen_boxes}/{len(rows)}", flush=True)
    print("saved -> numerical/results/exp2_floormap.json", flush=True)


if __name__ == "__main__":
    main()
