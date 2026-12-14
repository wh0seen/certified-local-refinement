"""Achievability floors: lower bounds on the error any correction can reach (Section 5.5).

Frozen-point floor (Proposition A.2): a point whose feature lies in conv(H_off) cannot be moved, so
its base error survives every correction. The floor is the largest base error over the frozen
samples.

Curvature floor (Proposition A.3): along a segment on which h_L has r+1 affine pieces, a d-neuron
correction has at most (r+1)(d+1) affine pieces, and a piecewise-affine function cannot follow a
constant-sign curvature kappa below  kappa * T^2 / (16 (r+1)^2 (d+1)^2).  The piece count r comes
from a one-dimensional sweep of the network's activations; kappa is a certified bound on the
second derivative of the *known* field f. A closed-form/interval kappa is system-specific and
supplied later -- here we give the formula, the activation sweep, and a finite-difference
*estimate* of kappa for exploration (not certified).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

import numpy as np

from ..models.networks import ReLUNetwork
from ..utils.geometry import Box, as_boxes
from .locality import LocalitySet
from .training import TargetFn, sample_region


@dataclass
class FrozenFloor:
    value: float
    argmax: Optional[np.ndarray]
    n_frozen: int
    n_samples: int


def frozen_point_floor(base: ReLUNetwork, f: TargetFn, region: Sequence[Box], loc: LocalitySet,
                       *, n: int = 2000, seed: int = 0, points: Optional[np.ndarray] = None,
                       reach_tol: float = 1e-7) -> FrozenFloor:
    """Largest base error over sampled points certified frozen by the reachability diagnostic."""
    if points is None:
        points = sample_region(as_boxes(region), n, np.random.default_rng(seed))
    H = base.features(points)
    base_err = np.max(np.abs(f(points) - base.forward(points)), axis=1)
    value, arg, n_frozen = 0.0, None, 0
    for i in range(len(points)):
        reachable, _, _, _ = loc.reachable(H[i], tol=reach_tol)
        if not reachable:
            n_frozen += 1
            if base_err[i] > value:
                value, arg = float(base_err[i]), points[i].copy()
    return FrozenFloor(value, arg, n_frozen, len(points))


def activation_pattern(base: ReLUNetwork, pts: np.ndarray) -> np.ndarray:
    """Binary ReLU activation pattern of all hidden neurons, shape (n, sum hidden)."""
    a = np.atleast_2d(np.asarray(pts, dtype=float))
    cols = []
    for k in range(base.L):
        z = a @ base.W[k].T + base.b[k]
        cols.append(z > 0)
        a = np.maximum(z, 0.0)
    return np.concatenate(cols, axis=1)


def piece_count_along_segment(base: ReLUNetwork, x0: np.ndarray, u: np.ndarray, T: float,
                              resolution: int = 4000) -> int:
    """Number r of breakpoints of t -> h_L(x0 + t u) on [0, T] (a 1-D activation sweep)."""
    ts = np.linspace(0.0, T, resolution)
    pts = np.asarray(x0, float)[None, :] + ts[:, None] * np.asarray(u, float)[None, :]
    pat = activation_pattern(base, pts)
    changed = np.any(pat[1:] != pat[:-1], axis=1)
    return int(np.count_nonzero(changed))


def curvature_floor_value(kappa: float, T: float, r: int, d: int) -> float:
    """kappa * T^2 / (16 (r+1)^2 (d+1)^2)  (Proposition A.3)."""
    return float(kappa) * float(T) ** 2 / (16.0 * (r + 1) ** 2 * (d + 1) ** 2)


def estimate_curvature_along_segment(f: TargetFn, x0: np.ndarray, u: np.ndarray, T: float,
                                     resolution: int = 400, tol: float = 1e-8
                                     ) -> Tuple[float, int, int]:
    """Finite-difference estimate of a constant-sign second derivative of some f_j along a segment.

    Returns (kappa, sign, component). NOT certified -- for exploration; a certified kappa comes
    from interval arithmetic on f's closed form (supplied per system). kappa is 0 if no component
    keeps a constant sign of curvature over the segment.
    """
    ts = np.linspace(0.0, T, resolution)
    pts = np.asarray(x0, float)[None, :] + ts[:, None] * np.asarray(u, float)[None, :]
    F = np.atleast_2d(f(pts))
    dt = ts[1] - ts[0]
    d2 = (F[2:] - 2 * F[1:-1] + F[:-2]) / dt ** 2
    best = (0.0, 0, -1)
    for j in range(F.shape[1]):
        col = d2[:, j]
        if np.all(col >= -tol):
            k = max(float(np.min(col)), 0.0); sign = 1
        elif np.all(col <= tol):
            k = max(float(np.min(-col)), 0.0); sign = -1
        else:
            k = 0.0; sign = 0
        if k > best[0]:
            best = (k, sign, j)
    return best


@dataclass
class CurvatureFloor:
    value: float
    kappa: float
    sign: int
    component: int
    r: int
    T: float
    d: int


def curvature_floor(base: ReLUNetwork, f: TargetFn, x0: np.ndarray, u: np.ndarray, T: float,
                    d: int, *, resolution_pieces: int = 4000, resolution_curv: int = 400,
                    kappa: Optional[float] = None) -> CurvatureFloor:
    """Curvature floor along a segment. If ``kappa`` is given (certified) it is used; otherwise a
    finite-difference estimate is taken (non-certified)."""
    u = np.asarray(u, float)
    u = u / np.linalg.norm(u)
    r = piece_count_along_segment(base, x0, u, T, resolution=resolution_pieces)
    if kappa is None:
        kappa, sign, comp = estimate_curvature_along_segment(f, x0, u, T, resolution=resolution_curv)
    else:
        sign, comp = 0, -1
    value = curvature_floor_value(kappa, T, r, d)
    return CurvatureFloor(value=value, kappa=float(kappa), sign=sign, component=comp, r=r, T=T, d=d)


def achievability_floor(frozen: FrozenFloor, curvature: CurvatureFloor) -> float:
    """phi(B) = max of the frozen-point and curvature floors (Section 5.7)."""
    return max(frozen.value, curvature.value)
