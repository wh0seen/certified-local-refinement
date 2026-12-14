"""Box certificate on the Mathiesen certifier, and footprint re-certification (paper Section 3, 5.6).

We reuse the upstream certifier (certified first-order Taylor models discharged by Marabou, with
adaptive splitting) as a black box that, given a box and a target error, returns certified /
counterexample. To turn it into a box certificate we (a) tile the domain into boxes, and (b) read
off each box's bound ``eps_B`` by bisection on the target, giving ``eps_C = max_B eps_B`` and the
worst box. Footprint re-certification re-runs the certifier only on the boxes that intersect the
selected region and inherits the rest verbatim.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np

from certified_neural_approximations.linearization import default_linearization
from certified_neural_approximations.certification_results import CertificationRegion
from certified_neural_approximations.verification import MarabouTaylorStrategy

from ..utils.geometry import Box


def _load(onnx_path):
    from maraboupy import Marabou
    return Marabou.read_onnx(onnx_path)


@dataclass
class CertBox:
    center: np.ndarray
    radius: np.ndarray
    eps_B: float

    def as_box(self) -> Box:
        return Box(self.center - self.radius, self.center + self.radius)

    def meets(self, R: List[Box], tol: float = 1e-9) -> bool:
        b = self.as_box()
        for r in R:
            if np.all(b.lo <= r.hi + tol) and np.all(b.hi >= r.lo - tol):
                return True
        return False


class BoxCertifier:
    """Per-box certified decision via the upstream Marabou+Taylor certifier."""

    def __init__(self, onnx_path: str, dyn):
        self.net = _load(onnx_path)
        self.dyn = dyn
        self.lin = default_linearization(dyn)
        self.solves = 0

    def certify_region(self, center, radius, output_dim, eps, split_cap=300) -> bool:
        stack = [CertificationRegion(center.astype(float).copy(), radius.astype(float).copy(),
                                     output_dim=output_dim)]
        n = 0
        while stack:
            n += 1
            if n > split_cap:
                return False
            r = stack.pop()
            self.solves += 1
            res = MarabouTaylorStrategy._verify(self.net, self.dyn, self.lin, r, eps)
            if res.isunsat():
                return False
            if res.issat():
                continue
            if res.hasnewsamples():
                stack.extend(res.newsamples())
            else:
                return False
        return True

    def certify_box(self, center, radius, eps) -> bool:
        return all(self.certify_region(center, radius, j, eps) for j in range(self.dyn.output_dim))

    def box_bound(self, center, radius, hi, lo=0.0, steps=7) -> Optional[float]:
        """Smallest eps in (lo, hi] the box certifies at, by bisection. None if even hi fails."""
        if not self.certify_box(center, radius, hi):
            return None
        for _ in range(steps):
            mid = 0.5 * (lo + hi)
            if self.certify_box(center, radius, mid):
                hi = mid
            else:
                lo = mid
        return hi


def tile(X: Box, n_div) -> Tuple[np.ndarray, np.ndarray]:
    """Tile X into n_div boxes per axis; return (centers [N, dim], radius [dim])."""
    n_div = np.broadcast_to(np.asarray(n_div), (X.dim,)).astype(int)
    radius = (X.hi - X.lo) / (2 * n_div)
    axes = [np.linspace(X.lo[i] + radius[i], X.hi[i] - radius[i], n_div[i]) for i in range(X.dim)]
    mesh = np.meshgrid(*axes, indexing="ij")
    centers = np.stack([m.ravel() for m in mesh], axis=1)
    return centers, radius


def _box_hi(net_eval, f, center, radius, hi_scale, hi_floor):
    b = Box(center - radius, center + radius)
    pts = b.grid(9)
    samp = float(np.max(np.abs(f(pts) - net_eval(pts))))
    return max(hi_floor, hi_scale * samp)


def build_certificate(onnx_path, dyn, X: Box, n_div, f, net_eval, hi_scale=1.6, hi_floor=0.03):
    """Tile X and read off each box's bound. ``net_eval`` is a fast forward (our ReLUNetwork) used
    only to set the bisection upper bound per box; certification itself uses the ONNX + Marabou."""
    cert = BoxCertifier(onnx_path, dyn)
    centers, radius = tile(X, n_div)
    boxes: List[CertBox] = []
    t0 = time.time()
    for c in centers:
        hi = _box_hi(net_eval, f, c, radius, hi_scale, hi_floor)
        eb = cert.box_bound(c, radius, hi)
        boxes.append(CertBox(c.copy(), radius.copy(), float(eb) if eb is not None else hi))
    eps = np.array([b.eps_B for b in boxes])
    return dict(boxes=boxes, eps_C=float(eps.max()), worst=int(eps.argmax()),
                solves=cert.solves, time=time.time() - t0)


def footprint_recert(base_cert, R, onnx_prime, dyn, f, net_prime_eval, hi_scale=1.6, hi_floor=0.03):
    """Re-certify N' on the boxes that intersect R; inherit the rest verbatim (Section 5.6)."""
    certP = BoxCertifier(onnx_prime, dyn)
    boxes = base_cert["boxes"]
    new_boxes: List[CertBox] = []
    t0 = time.time()
    n_touched = 0
    for b in boxes:
        if b.meets(R):
            n_touched += 1
            hi = _box_hi(net_prime_eval, f, b.center, b.radius, hi_scale, hi_floor)
            eb = certP.box_bound(b.center, b.radius, hi)
            new_boxes.append(CertBox(b.center, b.radius, float(eb) if eb is not None else hi))
        else:
            new_boxes.append(b)
    eps = np.array([b.eps_B for b in new_boxes])
    return dict(new_boxes=new_boxes, new_eps_C=float(eps.max()), n_touched=n_touched,
                n_total=len(boxes), reverify_time=time.time() - t0, solves=certP.solves)
