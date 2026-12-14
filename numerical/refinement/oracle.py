"""Exact MILP separation oracle (paper Section 5.3, Algorithm 1).

For neurons (W_down, b_down) and the frozen feature map h_L, decide whether every neuron is
off outside the selected region by computing

    mu = max_p  max_{y in X\\R}  ( w_p^T h_L(y) + b_p ).

A neuron is off everywhere outside R iff its maximum is <= 0 (Section 5.3). Over one box this is
a bounded mixed-integer linear program: the exact big-M encoding of the frozen ReLU network
(Tjeng et al. 2019), solved with HiGHS via ``scipy.optimize.milp``. Per-neuron pre-activation
bounds for the big-M constants come from interval bound propagation. The feasible ReLU encoding
depends only on the box, so it is built once per box and re-solved for each neuron's objective.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np
import scipy.sparse as sp
from scipy.optimize import Bounds, LinearConstraint, milp

from ..models.networks import ReLUNetwork
from ..utils.geometry import Box


def ibp_bounds(net: ReLUNetwork, box: Box) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Interval bounds on each hidden pre-activation over the box (for big-M constants)."""
    lo, hi = box.lo.copy(), box.hi.copy()
    bounds: List[Tuple[np.ndarray, np.ndarray]] = []
    for k in range(net.L):
        c = 0.5 * (lo + hi)
        r = 0.5 * (hi - lo)
        W, b = net.W[k], net.b[k]
        zc = W @ c + b
        zr = np.abs(W) @ r
        zl, zu = zc - zr, zc + zr
        bounds.append((zl, zu))
        lo, hi = np.maximum(zl, 0.0), np.maximum(zu, 0.0)
    return bounds


@dataclass
class _OracleResult:
    mu: float
    y_star: Optional[np.ndarray]
    neuron: int
    box: int


class _BoxModel:
    """MILP encoding of a frozen ReLU network over one input box.

    Variables (in order): y (input) ; per hidden layer k: zhat_k (pre-act), a_k (post-act) ;
    then one binary delta per *unstable* neuron. The objective (a neuron w_p) is set at solve
    time on the last hidden activation a_{L-1} = h_L.
    """

    def __init__(self, net: ReLUNetwork, box: Box):
        self.net = net
        self.box = box
        self.pre = ibp_bounds(net, box)


        self.n = net.input_dim
        self.y_idx = np.arange(self.n)
        cur = self.n
        self.z_idx: List[np.ndarray] = []
        self.a_idx: List[np.ndarray] = []
        for k in range(net.L):
            nk = net.hidden_sizes[k]
            self.z_idx.append(np.arange(cur, cur + nk)); cur += nk
            self.a_idx.append(np.arange(cur, cur + nk)); cur += nk

        self.delta_of: List[np.ndarray] = []
        for k in range(net.L):
            zl, zu = self.pre[k]
            unstable = (zl < 0) & (zu > 0)
            didx = -np.ones(net.hidden_sizes[k], dtype=int)
            for j in np.where(unstable)[0]:
                didx[j] = cur; cur += 1
            self.delta_of.append(didx)
        self.num_vars = cur

        self._build()

    def _build(self) -> None:
        net = self.net
        rows_A: List[np.ndarray] = []
        lb: List[float] = []
        ub: List[float] = []

        def add_row(coeffs: dict, low: float, up: float):
            row = np.zeros(self.num_vars)
            for idx, v in coeffs.items():
                row[idx] += v
            rows_A.append(row); lb.append(low); ub.append(up)

        for k in range(net.L):
            W, b = net.W[k], net.b[k]
            prev = self.y_idx if k == 0 else self.a_idx[k - 1]
            zl, zu = self.pre[k]
            for j in range(net.hidden_sizes[k]):
                zj = self.z_idx[k][j]

                coeffs = {zj: 1.0}
                for i, wi in enumerate(W[j]):
                    if wi != 0.0:
                        coeffs[prev[i]] = coeffs.get(prev[i], 0.0) - wi
                add_row(coeffs, b[j], b[j])

                aj = self.a_idx[k][j]
                l, u = zl[j], zu[j]
                if l >= 0:
                    add_row({aj: 1.0, zj: -1.0}, 0.0, 0.0)
                elif u <= 0:
                    pass
                else:
                    dj = self.delta_of[k][j]
                    add_row({aj: 1.0, zj: -1.0}, 0.0, np.inf)
                    add_row({aj: 1.0, dj: -u}, -np.inf, 0.0)
                    add_row({aj: 1.0, zj: -1.0, dj: -l}, -np.inf, -l)

        self.A = sp.csr_matrix(np.vstack(rows_A)) if rows_A else sp.csr_matrix((0, self.num_vars))
        self.con_lb = np.array(lb)
        self.con_ub = np.array(ub)


        vlb = -np.inf * np.ones(self.num_vars)
        vub = np.inf * np.ones(self.num_vars)
        vlb[self.y_idx], vub[self.y_idx] = self.box.lo, self.box.hi
        for k in range(net.L):
            zl, zu = self.pre[k]
            vlb[self.z_idx[k]], vub[self.z_idx[k]] = zl, zu
            vlb[self.a_idx[k]] = 0.0
            vub[self.a_idx[k]] = np.maximum(zu, 0.0)
        integrality = np.zeros(self.num_vars)
        for k in range(net.L):
            for j in np.where(self.delta_of[k] >= 0)[0]:
                dj = self.delta_of[k][j]
                vlb[dj], vub[dj] = 0.0, 1.0
                integrality[dj] = 1
        self.bounds = Bounds(vlb, vub)
        self.integrality = integrality

    def maximize(self, w: np.ndarray, b: float, time_limit: Optional[float] = None
                 ) -> Tuple[float, np.ndarray]:
        """max_{y in box} w^T h_L(y) + b, returning (value, y*)."""
        c = np.zeros(self.num_vars)
        c[self.a_idx[self.net.L - 1]] = -np.asarray(w, dtype=float)
        options = {"presolve": True, "mip_rel_gap": 0.0}
        if time_limit is not None:
            options["time_limit"] = time_limit
        res = milp(c=c, integrality=self.integrality, bounds=self.bounds,
                   constraints=LinearConstraint(self.A, self.con_lb, self.con_ub),
                   options=options)
        if not res.success or res.x is None:
            raise RuntimeError(f"oracle MILP failed on a box: {res.message}")
        value = -res.fun + float(b)
        y_star = np.asarray(res.x)[self.y_idx].copy()
        return value, y_star


def separation_oracle(net: ReLUNetwork, W_down: np.ndarray, b_down: np.ndarray,
                      comp_boxes: List[Box], time_limit: Optional[float] = None
                      ) -> _OracleResult:
    """One pass of Algorithm 1's Oracle(W_down, b_down): worst violation over neurons and boxes."""
    W_down = np.atleast_2d(np.asarray(W_down, dtype=float))
    b_down = np.asarray(b_down, dtype=float).ravel()
    best = _OracleResult(mu=-np.inf, y_star=None, neuron=-1, box=-1)
    for bi, box in enumerate(comp_boxes):
        model = _BoxModel(net, box)
        for p in range(W_down.shape[0]):
            val, y = model.maximize(W_down[p], b_down[p], time_limit=time_limit)
            if val > best.mu:
                best = _OracleResult(mu=val, y_star=y, neuron=p, box=bi)
    return best
