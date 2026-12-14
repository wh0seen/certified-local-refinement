"""Independent end-to-end check of goal (G2) on the delivered network.

The construction accepts a correction when a per-neuron oracle proves every adapter pre-activation
nonpositive off R, which implies Phi = 0 there (Theorem 1). This script does not reuse that argument.
It encodes the adapter's own ReLUs into the mixed-integer model and bounds the output quantity (G2)
actually asserts,

    sup_{y in X \ R} || N'(y) - N(y) ||_inf = sup || Phi(y) ||_inf ,

by maximising +Phi_j and -Phi_j over every box of X \ R at zero optimality gap. A zero range on every
box re-proves locality from the output side rather than from the sufficient condition the loop used.

Run:  python -u -m numerical.experiments.d2_locality_verify
"""
from __future__ import annotations

import json
import time
import warnings
from typing import List, Tuple

import numpy as np
import scipy.sparse as sp
from scipy.optimize import Bounds, LinearConstraint, milp

from numerical.models.networks import ReLUNetwork
from numerical.paths import RESULTS as RES
from numerical.refinement.oracle import _BoxModel
from numerical.systems.dynamics import get

from numerical.utils.geometry import Box, complement

warnings.filterwarnings("ignore")
TOL = 1e-9


def _phi_range_on_box(base: ReLUNetwork, M: np.ndarray, W_down: np.ndarray, b_down: np.ndarray,
                      box: Box, time_limit: float = 60.0) -> Tuple[float, int]:
    """max_j sup_{y in box} |Phi_j(y)|, with Phi = M ReLU(W_down h_L + b_down). Returns (value, solves)."""
    m = _BoxModel(base, box)
    hL = m.a_idx[base.L - 1]
    lo_h = np.zeros(len(hL))
    hi_h = m.bounds.ub[hL]

    d = W_down.shape[0]
    n0 = m.num_vars
    z_idx = np.arange(n0, n0 + d)
    a_idx = np.arange(n0 + d, n0 + 2 * d)
    cur = n0 + 2 * d

    Wp, Wn = np.maximum(W_down, 0.0), np.minimum(W_down, 0.0)
    zl = Wp @ lo_h + Wn @ hi_h + b_down
    zu = Wp @ hi_h + Wn @ lo_h + b_down

    rows: List[np.ndarray] = []
    clb: List[float] = []
    cub: List[float] = []

    def add(coeffs, low, up, width):
        r = np.zeros(width)
        for i, v in coeffs.items():
            r[i] += v
        rows.append(r); clb.append(low); cub.append(up)

    delta = -np.ones(d, dtype=int)
    for p in range(d):
        if zl[p] < 0 < zu[p]:
            delta[p] = cur; cur += 1
    width = cur

    for p in range(d):
        c = {z_idx[p]: 1.0}
        for i, wi in enumerate(W_down[p]):
            if wi != 0.0:
                c[hL[i]] = c.get(hL[i], 0.0) - wi
        add(c, b_down[p], b_down[p], width)
        if zl[p] >= 0:
            add({a_idx[p]: 1.0, z_idx[p]: -1.0}, 0.0, 0.0, width)
        elif zu[p] <= 0:
            pass
        else:
            dp = delta[p]
            add({a_idx[p]: 1.0, z_idx[p]: -1.0}, 0.0, np.inf, width)
            add({a_idx[p]: 1.0, dp: -zu[p]}, -np.inf, 0.0, width)
            add({a_idx[p]: 1.0, z_idx[p]: -1.0, dp: -zl[p]}, -np.inf, -zl[p], width)

    A = sp.vstack([sp.hstack([m.A, sp.csr_matrix((m.A.shape[0], width - n0))]),
                   sp.csr_matrix(np.vstack(rows))]).tocsr()
    con_lb = np.concatenate([m.con_lb, np.array(clb)])
    con_ub = np.concatenate([m.con_ub, np.array(cub)])

    vlb = np.full(width, -np.inf); vub = np.full(width, np.inf)
    vlb[:n0], vub[:n0] = m.bounds.lb, m.bounds.ub
    vlb[z_idx], vub[z_idx] = zl, zu
    vlb[a_idx], vub[a_idx] = 0.0, np.maximum(zu, 0.0)
    integrality = np.zeros(width)
    integrality[:n0] = m.integrality
    for p in np.where(delta >= 0)[0]:
        vlb[delta[p]], vub[delta[p]] = 0.0, 1.0
        integrality[delta[p]] = 1

    worst, solves = 0.0, 0
    for j in range(M.shape[0]):
        for sign in (1.0, -1.0):
            c = np.zeros(width)
            c[a_idx] = -sign * M[j]
            res = milp(c=c, integrality=integrality, bounds=Bounds(vlb, vub),
                       constraints=LinearConstraint(A, con_lb, con_ub),
                       options={"presolve": True, "mip_rel_gap": 0.0, "time_limit": time_limit})
            solves += 1
            if not res.success or res.x is None:
                raise RuntimeError(f"verification MILP failed: {res.message}")
            worst = max(worst, -res.fun)
    return worst, solves


def main():
    spec = get("VanDerPol")
    dom = spec.domain
    exp2 = json.load(open(f"{RES}/exp2_final.json"))
    centers = np.asarray(exp2["centers"]); radius = np.asarray(exp2["radius"])
    base = ReLUNetwork.from_onnx(f"{RES}/vanderpol_N.onnx")

    step = exp2["results"][0]
    i = int(step["i"])
    R = Box(centers[i] - radius, centers[i] + radius)
    prime = ReLUNetwork.from_onnx(f"{RES}/{step['onnx']}")


    M, W_down, b_down = _adapter_of(base, prime)
    off = complement(dom, [R])
    print(f"R = box {centers[i].tolist()},  X\\R is {len(off)} boxes,  adapter d={W_down.shape[0]}",
          flush=True)

    t0 = time.time(); worst = 0.0; solves = 0
    for k, b in enumerate(off):
        v, s = _phi_range_on_box(base, M, W_down, b_down, b)
        worst = max(worst, v); solves += s
        print(f"  box {k+1}/{len(off)}: sup|Phi| = {v:.3e}   ({s} solves)", flush=True)

    secs = time.time() - t0
    print(f"\n  sup over X\\R of ||N' - N||_inf = {worst:.3e}  "
          f"({'ZERO to solver tolerance' if worst <= TOL else 'NONZERO'})", flush=True)
    print(f"  {solves} MILP solves, {secs:.0f}s", flush=True)
    json.dump(dict(box=centers[i].tolist(), n_off_boxes=len(off), sup_residual=worst,
                   solves=solves, seconds=round(secs, 1), tol=TOL),
              open(f"{RES}/d2_locality_verify.json", "w"), indent=2)


def _adapter_of(base: ReLUNetwork, prime: ReLUNetwork):
    """Recover (M, W_down, b_down) from the unfolded N' against the frozen base."""
    n_h = base.hidden_sizes[base.L - 1]
    if len(prime.hidden_sizes) <= base.L:
        raise RuntimeError("N' has no added layer")
    W_down = prime.W[base.L][n_h:, :]
    b_down = prime.b[base.L][n_h:]
    M = prime.W_out[:, n_h:]
    return np.atleast_2d(M), np.atleast_2d(W_down), np.asarray(b_down).ravel()


if __name__ == "__main__":
    main()
