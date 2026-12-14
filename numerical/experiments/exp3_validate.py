"""Validate the IBP enclosure implementation before trusting the 0-reach result.

(1) SOUNDNESS: the IBP feature box over an off-region box must contain every feature of that box
    (a valid over-approximation). We sample and check the containment fraction (must be 1.0).
(2) CORRECT reach test: a neuron (w,b) with ||w||_inf<=1 is off over box k iff
    w.c^k + |w|.r^k + b <= 0 (support function). Reachable(h) = exists such (w,b) with w.h+b>0.
    This is the conv(union-of-boxes) test, not the weaker "h in some box".
(3) Finer slabs: split the complement into q pieces per axis and re-measure reach (tighter bound).

Run:  python -u -m numerical.experiments.exp3_validate
"""
from __future__ import annotations

import warnings

import numpy as np
from scipy.optimize import linprog

from numerical.models.networks import ReLUNetwork
from numerical.systems.dynamics import get
from numerical.utils.geometry import Box, complement
from numerical.refinement.oracle import ibp_bounds
from numerical.refinement.training import sample_region

warnings.filterwarnings("ignore")
from numerical.paths import RESULTS as RES


def feature_box(N, box):
    zl, zu = ibp_bounds(N, box)[N.L - 1]
    return np.maximum(zl, 0.0), np.maximum(zu, 0.0)


def split_box(b: Box, q: int):
    """Split box b into q pieces along its longest axis (repeatedly), returning up to q boxes."""
    boxes = [b]
    while len(boxes) < q:
        new = []
        for bb in boxes:
            ax = int(np.argmax(bb.hi - bb.lo))
            mid = 0.5 * (bb.lo[ax] + bb.hi[ax])
            lo2 = bb.hi.copy(); lo2[ax] = mid
            hi1 = bb.hi.copy(); hi1[ax] = mid
            new.append(Box(bb.lo.copy(), hi1))
            new.append(Box(lo2, bb.hi.copy()))
        boxes = new
    return boxes


def reachable_boxprop(h, fboxes, tol=1e-7):
    """LP: exists (w,b), ||w||_inf<=1, off over every feature box (support fn), on at h?
    vars = [w (nL), b, s (nL)] with s_j >= |w_j|. Maximise w.h + b; reachable if max > tol."""
    nL = len(h)
    nv = 2 * nL + 1
    c = np.zeros(nv); c[:nL] = -h; c[nL] = -1.0
    A, bub = [], []
    for j in range(nL):
        row = np.zeros(nv); row[j] = 1; row[nL + 1 + j] = -1; A.append(row); bub.append(0.0)
        row = np.zeros(nv); row[j] = -1; row[nL + 1 + j] = -1; A.append(row); bub.append(0.0)
    for (l, u) in fboxes:
        c_k = 0.5 * (l + u); r_k = 0.5 * (u - l)
        row = np.zeros(nv); row[:nL] = c_k; row[nL] = 1.0; row[nL + 1:] = r_k
        A.append(row); bub.append(0.0)
    bounds = [(-1, 1)] * nL + [(None, None)] + [(0, 1)] * nL
    res = linprog(c, A_ub=np.array(A), b_ub=np.array(bub), bounds=bounds, method="highs")
    return res.success and (-res.fun > tol)


def main():
    spec = get("VanDerPol"); X = spec.domain
    N = ReLUNetwork.from_onnx(f"{RES}/vanderpol_N.onnx")
    rng = np.random.default_rng(0)
    R = Box(np.array([-3.0, -3.0]), np.array([-2.0, -2.0]))
    comp = complement(X, [R])

    print("=== (1) IBP soundness: fraction of box features inside its IBP box (must be 1.0) ===",
          flush=True)
    for b in comp:
        l, u = feature_box(N, b)
        H = N.features(sample_region([b], 3000, rng))
        inside = float(np.mean(np.all((H >= l - 1e-9) & (H <= u + 1e-9), axis=1)))
        width = float(np.mean(u - l))
        print(f"  off-box {np.round(b.lo,1)}->{np.round(b.hi,1)}: inside={inside:.3f}  mean box width={width:.2f}",
              flush=True)

    print("\n=== (2)/(3) correct LP reach of the corner vs number of slabs ===", flush=True)
    Hr = N.features(sample_region([R], 300, rng))
    for q in (1, 4, 8, 16):
        fboxes = []
        for b in comp:
            for bb in split_box(b, q):
                fboxes.append(feature_box(N, bb))
        reach = float(np.mean([reachable_boxprop(Hr[i], fboxes) for i in range(len(Hr))]))
        print(f"  q={q:2d} ({len(fboxes)} feature boxes): reach_IBP = {reach:.3f}", flush=True)
    print("\n(lazy oracle on this corner delivered reach 1.00 with |H_off|=12, from Exp 1)", flush=True)


if __name__ == "__main__":
    main()
