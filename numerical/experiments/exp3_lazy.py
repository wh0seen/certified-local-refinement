"""Lazy oracle enclosure on the Exp-3 corner region, for the reach + cost baseline. Runs the CEGIS
enclosure loop and reports delivered reach (sampled fraction, exact per-point test), |H_off|, and
oracle rounds (= MILP separation solves). restarts=1 since we only need the enclosure.

Usage:  python -u -m numerical.experiments.exp3_lazy <ClassName>   (default VanDerPolOscillator)
"""
from __future__ import annotations

import json
import sys
import time
import warnings

import numpy as np

from certified_neural_approximations import dynamics as dyn_mod
from numerical.models.networks import ReLUNetwork
from numerical.systems.dynamics import wrap
from numerical.utils.geometry import Box
from numerical.refinement.refine import local_refine

warnings.filterwarnings("ignore")
from numerical.paths import RESULTS as RES


def corner_R(domain: Box, side: float = 1.0) -> Box:
    lo = domain.lo.copy()
    return Box(lo, np.minimum(lo + side, domain.hi))


def main():
    cls = sys.argv[1] if len(sys.argv) > 1 else "VanDerPolOscillator"
    dyn = getattr(dyn_mod, cls)(); dyn.hidden_sizes = [24, 24]
    spec = wrap(dyn)
    onnx = f"{RES}/exp3_{spec.name}.onnx" if spec.name != "VanDerPolOscillator" else f"{RES}/vanderpol_N.onnx"
    N = ReLUNetwork.from_onnx(onnx)
    X = spec.domain
    R = corner_R(X)
    rng = np.random.default_rng(0)
    t0 = time.time()
    res = local_refine(N, spec.f, X, [R], d=16, seed=0, restarts=1,
                       train_kwargs=dict(n_samples=4000, epochs=1000, patience=200, lr=1e-2,
                                         project_every=5),
                       max_rounds=20, oracle_time_limit=60.0)
    H = N.features(rng.uniform(R.lo, R.hi, size=(2000, spec.dim)))
    reach = float(np.mean([res.loc.reachable(H[i])[0] for i in range(len(H))]))
    secs = time.time() - t0
    print(f"LAZY {spec.name} ({spec.dim}D) corner: reach={reach:.3f} |H_off|={res.n_constraints} "
          f"rounds(=MILP solves)={res.rounds} converged={res.converged} time={secs:.0f}s",
          flush=True)
    json.dump(dict(system=spec.name, dim=int(spec.dim), reach=reach,
                   n_constraints=int(res.n_constraints), solves=int(res.rounds),
                   converged=bool(res.converged), seconds=round(secs, 1),
                   seconds_per_solve=round(secs / max(res.rounds, 1), 1)),
              open(f"{RES}/exp3_lazy_{spec.name}.json", "w"), indent=2)


if __name__ == "__main__":
    main()
