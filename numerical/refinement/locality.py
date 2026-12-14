"""The locality set Omega(H_off), the Euclidean projection Pi, and the reachability LP.

Omega(H_off) = { (w, b) : w^T eta + b <= 0  for all eta in H_off }   (Definition 3).
A neuron (w_p, b_p) kept in Omega is off wherever h_L lies in conv(H_off), which is how the
correction is confined to the selected region (Theorem 1). ``project`` is the Euclidean
projection Pi of a neuron onto Omega (a small QP, Section 5.4, solved with OSQP). ``reachable``
is the point diagnostic of Section 5.3: a point with feature h is reachable iff
h not in conv(H_off), decided by an LP with ||w||_inf <= 1.
"""
from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np
import osqp
import scipy.sparse as sp
from scipy.optimize import linprog


class LocalitySet:
    def __init__(self, n_L: int):
        self.n_L = int(n_L)
        self._H: List[np.ndarray] = []


    def add(self, eta: np.ndarray) -> None:
        self._H.append(np.asarray(eta, dtype=float).ravel())

    @property
    def H(self) -> np.ndarray:
        """Off-region features, shape (K, n_L)."""
        if not self._H:
            return np.zeros((0, self.n_L))
        return np.vstack(self._H)

    def __len__(self) -> int:
        return len(self._H)

    def constraint_matrix(self) -> np.ndarray:
        """G = [H | 1], so Omega = { z=[w;b] : G z <= 0 }, shape (K, n_L+1)."""
        H = self.H
        return np.hstack([H, np.ones((H.shape[0], 1))])

    def contains(self, w: np.ndarray, b: float, tol: float = 1e-7) -> bool:
        if len(self) == 0:
            return True
        z = np.concatenate([np.asarray(w, dtype=float).ravel(), [float(b)]])
        return bool(np.all(self.constraint_matrix() @ z <= tol))


    def project(self, w: np.ndarray, b: float, margin: float = 0.0) -> Tuple[np.ndarray, float]:
        w = np.asarray(w, dtype=float).ravel()
        z0 = np.concatenate([w, [float(b)]])
        if len(self) == 0:
            return w.copy(), float(b)
        n = self.n_L + 1
        P = sp.identity(n, format="csc")
        q = -z0
        G = sp.csc_matrix(self.constraint_matrix())
        u = np.full(G.shape[0], -margin)
        l = np.full(G.shape[0], -np.inf)
        prob = osqp.OSQP()
        prob.setup(P=P, q=q, A=G, l=l, u=u, verbose=False,
                   eps_abs=1e-9, eps_rel=1e-9, max_iter=20000, polish=False)
        res = prob.solve()
        z = np.asarray(res.x, dtype=float)
        if z is None or not np.all(np.isfinite(z)):
            raise RuntimeError("projection QP failed")
        return z[:self.n_L].copy(), float(z[self.n_L])

    def project_neurons(self, W_down: np.ndarray, b_down: np.ndarray,
                        margin: float = 0.0) -> Tuple[np.ndarray, np.ndarray]:
        """Project every adapter neuron (independent QPs)."""
        W_down = np.asarray(W_down, dtype=float)
        b_down = np.asarray(b_down, dtype=float).ravel()
        Wp = np.empty_like(W_down)
        bp = np.empty_like(b_down)
        for p in range(W_down.shape[0]):
            Wp[p], bp[p] = self.project(W_down[p], b_down[p], margin=margin)
        return Wp, bp


    def reachable(self, h: np.ndarray, tol: float = 1e-7
                  ) -> Tuple[bool, float, Optional[np.ndarray], Optional[float]]:
        """Is a point with feature h reachable (h not in conv(H_off))?

        Solves  max_{w,b} w^T h + b  s.t.  ||w||_inf <= 1, (w,b) in Omega.
        Returns (reachable, optimum, w*, b*). With no constraints yet, every point is reachable.
        """
        h = np.asarray(h, dtype=float).ravel()
        if len(self) == 0:
            return True, np.inf, None, None
        n = self.n_L + 1
        c = np.concatenate([h, [1.0]])
        G = self.constraint_matrix()
        bounds = [(-1.0, 1.0)] * self.n_L + [(None, None)]
        res = linprog(c=-c, A_ub=G, b_ub=np.zeros(G.shape[0]), bounds=bounds, method="highs")
        if not res.success:
            raise RuntimeError(f"reachability LP failed: {res.message}")
        opt = float(-res.fun)
        z = res.x
        return (opt > tol), opt, z[:self.n_L].copy(), float(z[self.n_L])


def in_convex_hull(H: np.ndarray, q: np.ndarray, tol: float = 1e-7) -> bool:
    """Direct test q in conv(rows of H) via LP feasibility (used to cross-check reachable)."""
    H = np.atleast_2d(np.asarray(H, dtype=float))
    q = np.asarray(q, dtype=float).ravel()
    K = H.shape[0]
    if K == 0:
        return False

    A_eq = np.vstack([H.T, np.ones((1, K))])
    b_eq = np.concatenate([q, [1.0]])
    res = linprog(c=np.zeros(K), A_eq=A_eq, b_eq=b_eq, bounds=[(0, None)] * K, method="highs")
    return bool(res.success and res.status == 0)
