"""Axis-aligned boxes and the operations the refinement engine needs on them.

A box is stored as two 1-D numpy arrays ``(lo, hi)`` with ``lo <= hi`` componentwise.
The domain ``X`` and the selected region ``R`` (a box or a finite union of boxes) are
expressed with these, and ``complement`` returns ``X \\ R`` as a finite union of boxes, which
is what the MILP oracle iterates over (paper Section 5.3).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence

import numpy as np


@dataclass(frozen=True)
class Box:
    lo: np.ndarray
    hi: np.ndarray

    def __post_init__(self):
        lo = np.asarray(self.lo, dtype=float)
        hi = np.asarray(self.hi, dtype=float)
        if lo.shape != hi.shape:
            raise ValueError("lo and hi must have the same shape")
        if np.any(lo > hi + 1e-12):
            raise ValueError("lo must be <= hi componentwise")
        object.__setattr__(self, "lo", lo)
        object.__setattr__(self, "hi", hi)

    @property
    def dim(self) -> int:
        return self.lo.size

    @property
    def center(self) -> np.ndarray:
        return 0.5 * (self.lo + self.hi)

    @property
    def radius(self) -> np.ndarray:
        return 0.5 * (self.hi - self.lo)

    def is_empty(self, tol: float = 1e-12) -> bool:
        return bool(np.any(self.hi - self.lo <= tol))

    def contains(self, x: np.ndarray, tol: float = 1e-9) -> bool:
        x = np.asarray(x, dtype=float)
        return bool(np.all(x >= self.lo - tol) and np.all(x <= self.hi + tol))

    def sample(self, n: int, rng: np.random.Generator) -> np.ndarray:
        """n uniform samples, shape (n, dim)."""
        return rng.uniform(self.lo, self.hi, size=(n, self.dim))

    def grid(self, per_axis: int) -> np.ndarray:
        """Regular grid, shape (per_axis**dim, dim). Small dims only (testing)."""
        axes = [np.linspace(self.lo[i], self.hi[i], per_axis) for i in range(self.dim)]
        mesh = np.meshgrid(*axes, indexing="ij")
        return np.stack([m.ravel() for m in mesh], axis=1)


def _subtract_box(outer: Box, inner: Box) -> List[Box]:
    """outer \\ inner as a union of up to 2*dim boxes (empty pieces dropped).

    Splits ``outer`` slab by slab along each axis around ``inner``. If ``inner`` does not
    meet ``outer`` the result is just ``[outer]``; if ``inner`` covers ``outer`` it is ``[]``.
    """

    clo = np.maximum(outer.lo, inner.lo)
    chi = np.minimum(outer.hi, inner.hi)
    if np.any(clo >= chi):
        return [outer]

    pieces: List[Box] = []
    lo = outer.lo.copy()
    hi = outer.hi.copy()

    cur_lo = outer.lo.copy()
    cur_hi = outer.hi.copy()
    for i in range(outer.dim):

        if clo[i] > cur_lo[i] + 1e-15:
            plo = cur_lo.copy()
            phi = cur_hi.copy()
            phi[i] = clo[i]
            pieces.append(Box(plo, phi))

        if chi[i] < cur_hi[i] - 1e-15:
            plo = cur_lo.copy()
            phi = cur_hi.copy()
            plo[i] = chi[i]
            pieces.append(Box(plo, phi))

        cur_lo[i] = clo[i]
        cur_hi[i] = chi[i]
    return [p for p in pieces if not p.is_empty()]


def complement(X: Box, R: Sequence[Box]) -> List[Box]:
    """``X \\ (union of R)`` as a finite union of disjoint boxes (Section 5.3).

    Iteratively subtracts each region box from the running list of remaining boxes.
    """
    if isinstance(R, Box):
        R = [R]
    remaining: List[Box] = [X]
    for r in R:
        nxt: List[Box] = []
        for piece in remaining:
            nxt.extend(_subtract_box(piece, r))
        remaining = nxt
    return remaining


def as_boxes(R) -> List[Box]:
    """Normalise a region argument (Box or iterable of Box) to a list of boxes."""
    if isinstance(R, Box):
        return [R]
    return list(R)
