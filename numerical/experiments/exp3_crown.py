"""CROWN enclosure (hand-rolled, Zhang et al. 2018): backward linear bounds on the last hidden
pre-activation over an input box, using IBP for the intermediate pre-activation bounds that drive
the ReLU relaxations. Tighter than IBP; used as the second bound-propagation baseline in Exp 3.

Includes validation: (a) SOUNDNESS -- the CROWN feature box must contain every feature of the box;
(b) TIGHTNESS -- CROWN box must be contained in (no wider than) the IBP box; (c) the reach-vs-slabs
curve for CROWN vs IBP on the Van der Pol corner.

Run:  python -u -m numerical.experiments.exp3_crown
"""
from __future__ import annotations

import warnings

import numpy as np

from numerical.models.networks import ReLUNetwork
from numerical.systems.dynamics import get
from numerical.utils.geometry import Box, complement
from numerical.refinement.oracle import ibp_bounds
from numerical.refinement.training import sample_region
from numerical.experiments.exp3_validate import feature_box as ibp_feature_box, reachable_boxprop, split_box

warnings.filterwarnings("ignore")
from numerical.paths import RESULTS as RES


def crown_preact_bounds(N, box: Box):
    """CROWN lower/upper bounds on the last hidden pre-activation z_{L-1} over the input box."""
    c = 0.5 * (box.lo + box.hi); r = 0.5 * (box.hi - box.lo)
    pre = ibp_bounds(N, box)
    L = N.L

    def backward(upper: bool):
        A = N.W[L - 1].copy().astype(float)
        bias = N.b[L - 1].copy().astype(float)
        for k in range(L - 2, -1, -1):
            zl, zu = pre[k]
            unstable = (zl < 0) & (zu > 0)
            stable_pos = zl >= 0
            slope_u = np.where(unstable, zu / (zu - zl + 1e-12), 0.0)
            inter_u = np.where(unstable, -slope_u * zl, 0.0)
            alpha = np.where(unstable, (zu >= -zl).astype(float), 0.0)
            up_slope = np.where(stable_pos, 1.0, slope_u)
            up_inter = np.where(stable_pos, 0.0, inter_u)
            lo_slope = np.where(stable_pos, 1.0, alpha)
            pos = A >= 0
            if upper:
                slope = np.where(pos, up_slope[None, :], lo_slope[None, :])
                inter = np.where(pos, up_inter[None, :], 0.0)
            else:
                slope = np.where(pos, lo_slope[None, :], up_slope[None, :])
                inter = np.where(pos, 0.0, up_inter[None, :])
            bias = bias + np.sum(A * inter, axis=1)
            Az = A * slope
            bias = bias + Az @ N.b[k]
            A = Az @ N.W[k]
        center = A @ c + bias
        radius = np.abs(A) @ r
        return center, radius

    cu, ru = backward(upper=True); zu = cu + ru
    cl, rl = backward(upper=False); zl = cl - rl
    return zl, zu


def crown_feature_box(N, box: Box):
    zl, zu = crown_preact_bounds(N, box)
    return np.maximum(zl, 0.0), np.maximum(zu, 0.0)


def main():
    spec = get("VanDerPol"); X = spec.domain
    N = ReLUNetwork.from_onnx(f"{RES}/vanderpol_N.onnx")
    rng = np.random.default_rng(0)
    R = Box(np.array([-3.0, -3.0]), np.array([-2.0, -2.0]))
    comp = complement(X, [R])

    print("=== CROWN validation: soundness (inside==1.0) and tightness (CROWN width <= IBP width) ===",
          flush=True)
    for b in comp:
        cl, cu = crown_feature_box(N, b)
        il, iu = ibp_feature_box(N, b)
        H = N.features(sample_region([b], 3000, rng))
        inside = float(np.mean(np.all((H >= cl - 1e-7) & (H <= cu + 1e-7), axis=1)))
        print(f"  off-box {np.round(b.lo,1)}->{np.round(b.hi,1)}: inside={inside:.3f}  "
              f"CROWN width={np.mean(cu-cl):.2f}  IBP width={np.mean(iu-il):.2f}", flush=True)

    print("\n=== reach vs slabs: IBP and CROWN on the corner (lazy exact = 1.00, |H_off|=12) ===",
          flush=True)
    Hr = N.features(sample_region([R], 300, rng))
    print(f"  {'q':>3} {'boxes':>6} | {'reach_IBP':>9} | {'reach_CROWN':>11}", flush=True)
    for q in (1, 4, 8, 16, 32):
        ibp_boxes, crown_boxes = [], []
        for b in comp:
            for bb in split_box(b, q):
                ibp_boxes.append(ibp_feature_box(N, bb))
                crown_boxes.append(crown_feature_box(N, bb))
        r_ibp = float(np.mean([reachable_boxprop(Hr[i], ibp_boxes) for i in range(len(Hr))]))
        r_crown = float(np.mean([reachable_boxprop(Hr[i], crown_boxes) for i in range(len(Hr))]))
        print(f"  {q:>3} {len(ibp_boxes):>6} | {r_ibp:>9.3f} | {r_crown:>11.3f}", flush=True)


if __name__ == "__main__":
    main()
