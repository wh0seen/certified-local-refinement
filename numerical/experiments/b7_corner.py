"""B7 follow-up: the certified bound on the box actually being corrected.

eps_C and the footprint maximum are attained at boxes no adapter modifies, so they cannot vary with
the seed. This re-certifies the corrected box alone for each saved network, which is the quantity
Table D.2 reports.

Run:  python -u -m numerical.experiments.b7_corner

The certifier's bisection bracket is the one specified in Appendix C.3 (1.6 scaling, floor 0.03).
"""
from __future__ import annotations

import glob
import json
import os
import re
import time
import warnings

import numpy as np

from numerical.certification.boxcert import BoxCertifier, _box_hi
from numerical.models.networks import ReLUNetwork
from numerical.systems.dynamics import get

warnings.filterwarnings("ignore")
from numerical.paths import RESULTS as RES
SEEDS = [0, 10, 20]
HI_SCALE, HI_FLOOR = 1.6, 0.03


def main():
    spec = get("VanDerPol")
    z = np.load(f"{RES}/exp1_vanderpol_cert.npz")
    centers, radius, base = z["centers"], np.asarray(z["radius"]), z["eps_B_base"]
    ci = int(np.argmax(base))
    c = centers[ci]
    print(f"corrected box {c.tolist()}, base certified bound {base[ci]:.4f}", flush=True)

    rows = []
    for s in SEEDS:
        path = f"{RES}/b7_seed{s}.onnx"
        if not os.path.exists(path):
            print(f"  seed {s}: no network yet, skipping", flush=True)
            continue
        t0 = time.time()
        net = ReLUNetwork.from_onnx(path)
        cert = BoxCertifier(path, spec.dyn)
        hi = _box_hi(net.forward, spec.f, c, radius, HI_SCALE, HI_FLOOR)
        eb = cert.box_bound(c, radius, hi)
        eb = float(eb) if eb is not None else float(hi)
        rows.append(dict(seed=s, eps_corner=eb, solves=int(cert.solves),
                         seconds=round(time.time() - t0, 1)))
        print(f"  seed {s:2d}: certified corner bound = {eb:.4f}   "
              f"({cert.solves} solves, {time.time()-t0:.0f}s)", flush=True)

    if len(rows) >= 2:
        v = np.array([r["eps_corner"] for r in rows])
        print(f"\n  corner bound over {len(v)} seeds: mean={v.mean():.4f}  std={v.std(ddof=1):.4f}  "
              f"min={v.min():.4f}  max={v.max():.4f}", flush=True)
    json.dump(rows, open(f"{RES}/b7_corner.json", "w"), indent=2)
    print("saved -> b7_corner.json", flush=True)


if __name__ == "__main__":
    main()
