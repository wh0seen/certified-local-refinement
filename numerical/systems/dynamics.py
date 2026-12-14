"""Wrap Mathiesen dynamical systems as targets for the refinement engine.

A Mathiesen `DynamicalSystem` evaluates with the ``[dim, batch]`` convention (it indexes
``x[0], x[1], ...``); our engine uses ``[batch, dim]``. ``wrap`` exposes ``f(X)`` in our
convention, together with the domain as a `Box` and the base architecture / target error the
benchmark ships with.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, List, Optional

import numpy as np

from certified_neural_approximations.dynamics import (
    JetEngine, VanDerPolOscillator, Exponential,
    NonLipschitzVectorField1, NonLipschitzVectorField2,
)
from ..utils.geometry import Box


@dataclass
class SystemSpec:
    name: str
    f: Callable[[np.ndarray], np.ndarray]
    domain: Box
    hidden_sizes: List[int]
    epsilon: float
    dyn: object

    @property
    def dim(self) -> int:
        return self.domain.dim


def wrap(dyn) -> SystemSpec:
    dom = dyn.input_domain
    lo = np.array([d[0] for d in dom], dtype=float)
    hi = np.array([d[1] for d in dom], dtype=float)

    def f(X: np.ndarray) -> np.ndarray:
        X = np.atleast_2d(np.asarray(X, dtype=float))
        y = dyn(X.T)
        return np.asarray(y, dtype=float).T

    return SystemSpec(dyn.system_name, f, Box(lo, hi),
                      list(dyn.hidden_sizes), float(dyn.epsilon), dyn)


_REGISTRY_2D = {
    "JetEngine": JetEngine,
    "VanDerPol": VanDerPolOscillator,
    "Exponential": Exponential,
    "NL1": NonLipschitzVectorField1,
    "NL2": NonLipschitzVectorField2,
}


def get(name: str) -> SystemSpec:
    return wrap(_REGISTRY_2D[name]())


def candidates_2d(names: Optional[List[str]] = None) -> List[SystemSpec]:
    names = names or list(_REGISTRY_2D)
    return [wrap(_REGISTRY_2D[n]()) for n in names]
