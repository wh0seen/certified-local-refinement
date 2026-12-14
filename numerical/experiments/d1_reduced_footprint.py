"""Reduced footprint: re-certify only the box that overlaps R's interior.

Corollary A.2 shows a box that intersects R only in its boundary keeps its bound verbatim, so the touched set
"B intersects R" is larger than soundness requires. When R is one certificate box B, only B itself
overlaps int(B), so the strict footprint is 1 box rather than the 4 the implementation re-certifies.

This script re-certifies that single box for the first correction of the worst-first loop and reports
its query count against the 4-box footprint recorded by exp2_minimax.py. It does not apply to the
flagship of exp1, whose R is a square spanning the interiors of all four boxes it intersects.

Run:  python -u -m numerical.experiments.d1_reduced_footprint
"""
from __future__ import annotations

import json
import time
import warnings

import numpy as np

from numerical.certification.boxcert import BoxCertifier, _box_hi
from numerical.models.networks import ReLUNetwork
from numerical.paths import RESULTS as RES
from numerical.systems.dynamics import get

warnings.filterwarnings("ignore")
HI_SCALE, HI_FLOOR = 1.6, 0.03


def main():
    spec = get("VanDerPol")
    exp2 = json.load(open(f"{RES}/exp2_final.json"))
    step = exp2["results"][0]
    centers = np.asarray(exp2["centers"])
    radius = np.asarray(exp2["radius"])
    i = int(step["i"])
    c = centers[i]
    path = f"{RES}/{step['onnx']}"

    print(f"corrected box {c.tolist()}  (R is this box)", flush=True)
    print(f"  implementation footprint : {step['footprint_touched']} boxes, "
          f"{step['footprint_queries']} queries", flush=True)

    net = ReLUNetwork.from_onnx(path)
    cert = BoxCertifier(path, spec.dyn)
    t0 = time.time()
    hi = _box_hi(net.forward, spec.f, c, radius, HI_SCALE, HI_FLOOR)
    eb = cert.box_bound(c, radius, hi)
    eb = float(eb) if eb is not None else float(hi)
    secs = time.time() - t0

    out = dict(box=c.tolist(), eps_B=eb, queries=int(cert.solves), seconds=round(secs, 1),
               full_footprint_boxes=int(step["footprint_touched"]),
               full_footprint_queries=int(step["footprint_queries"]),
               eps_B_full=float(step["cert_after"]))
    print(f"  strict footprint         : 1 box, {out['queries']} queries "
          f"({secs:.0f}s)", flush=True)
    print(f"  certified bound          : {eb:.4f} (loop reported {step['cert_after']:.4f})",
          flush=True)
    print(f"  saving {out['queries']}/{out['full_footprint_queries']} = "
          f"{100*out['queries']/out['full_footprint_queries']:.0f}% of the queries", flush=True)
    json.dump(out, open(f"{RES}/d1_reduced_footprint.json", "w"), indent=2)


if __name__ == "__main__":
    main()
