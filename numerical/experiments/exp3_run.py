"""Exp 3 driver: run the bound-propagation baselines (IBP, CROWN) and the enumeration cost on a
trained sweep net, over a corner selected region. Reports reach-vs-slabs and the linear-region
count. The lazy oracle is run separately (exp3_lazy) because it is the slow, MILP-driven method.

Every enclosure/per-point test is exact; only the reach fraction is sampled (N points in R).

Usage:  python -u -m numerical.experiments.exp3_run <ClassName> [N_reach]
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
from numerical.utils.geometry import Box, complement
from numerical.refinement.floors import activation_pattern
from numerical.experiments.exp3_validate import feature_box as ibp_feature_box, reachable_boxprop, split_box
from numerical.experiments.exp3_crown import crown_feature_box

warnings.filterwarnings("ignore")
from numerical.paths import RESULTS as RES


def corner_R(domain: Box, side: float = 1.0) -> Box:
    lo = domain.lo.copy()
    hi = np.minimum(lo + side, domain.hi)
    return Box(lo, hi)


def main():
    cls = sys.argv[1]
    N_reach = int(sys.argv[2]) if len(sys.argv) > 2 else 500
    dyn = getattr(dyn_mod, cls)(); dyn.hidden_sizes = [24, 24]
    spec = wrap(dyn)
    N = ReLUNetwork.from_onnx(f"{RES}/exp3_{spec.name}.onnx")
    X = spec.domain
    R = corner_R(X)
    comp = complement(X, [R])
    rng = np.random.default_rng(0)
    print(f"{spec.name} ({spec.dim}D): R corner {list(zip(np.round(R.lo,2),np.round(R.hi,2)))}, "
          f"{len(comp)} off-boxes, n_L={N.n_L}", flush=True)


    t0 = time.time()
    Xpts = rng.uniform(X.lo, X.hi, size=(40000, spec.dim))
    regions = int(len(np.unique(activation_pattern(N, Xpts), axis=0)))
    print(f"  linear regions over X (40k sample) = {regions}  [{time.time()-t0:.1f}s]", flush=True)

    Hr = N.features(rng.uniform(R.lo, R.hi, size=(N_reach, spec.dim)))
    rows = []
    print(f"  {'q':>3} {'boxes':>6} | {'reach_IBP':>9} | {'reach_CROWN':>11}", flush=True)
    for q in (1, 4, 8, 16, 32):
        ibp_boxes, crown_boxes = [], []
        for b in comp:
            for bb in split_box(b, q):
                ibp_boxes.append(ibp_feature_box(N, bb))
                crown_boxes.append(crown_feature_box(N, bb))
        r_ibp = float(np.mean([reachable_boxprop(Hr[i], ibp_boxes) for i in range(len(Hr))]))
        r_crown = float(np.mean([reachable_boxprop(Hr[i], crown_boxes) for i in range(len(Hr))]))
        rows.append(dict(q=q, boxes=len(ibp_boxes), reach_ibp=r_ibp, reach_crown=r_crown))
        print(f"  {q:>3} {len(ibp_boxes):>6} | {r_ibp:>9.3f} | {r_crown:>11.3f}", flush=True)

    json.dump(dict(system=spec.name, dim=spec.dim, R=[R.lo.tolist(), R.hi.tolist()],
                   regions=regions, n_off_boxes=len(comp), rows=rows),
              open(f"{RES}/exp3_{spec.name}.json", "w"), indent=2)
    print(f"saved -> exp3_{spec.name}.json", flush=True)


if __name__ == "__main__":
    main()
