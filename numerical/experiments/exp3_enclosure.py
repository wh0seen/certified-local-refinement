"""Exp 3: enclosure construction comparison. System 1 = Van der Pol (2D).

Compares ways to build the off-region enclosure of Section 5.3:
  - lazy MILP oracle (ours): exact hull via CEGIS separation;
  - vertex enumeration: exact hull via the network's linear regions (intractable in high dim);
  - IBP / CROWN: over-approximation by bound propagation (a union of feature boxes).
Metric: reach delivered (fraction of R reachable, sampled) + construction cost.

This first pass probes the IBP-vs-exact reach gap across candidate selected regions, to pick an
R where bound propagation actually under-reports (a sharp corner gives everyone full reach).

Run:  python -u -m numerical.experiments.exp3_enclosure
"""
from __future__ import annotations

import warnings

import numpy as np

from numerical.models.networks import ReLUNetwork
from numerical.systems.dynamics import get
from numerical.utils.geometry import Box, complement
from numerical.refinement.locality import LocalitySet
from numerical.refinement.oracle import ibp_bounds
from numerical.refinement.training import sample_region

warnings.filterwarnings("ignore")
from numerical.paths import RESULTS as RES


def ibp_feature_boxes(N, offboxes):
    """One feature box [l,u] per off-region box: IBP to the last hidden layer, post-ReLU."""
    fboxes = []
    for b in offboxes:
        zl, zu = ibp_bounds(N, b)[N.L - 1]
        fboxes.append((np.maximum(zl, 0.0), np.maximum(zu, 0.0)))
    return fboxes


def reach_boxes(H, fboxes, tol=1e-9):
    """Reachable = feature not inside ANY of the (over-approximating) feature boxes."""
    frozen = np.zeros(len(H), dtype=bool)
    for (l, u) in fboxes:
        frozen |= np.all((H >= l - tol) & (H <= u + tol), axis=1)
    return ~frozen


def reach_hull(loc, H):
    """Reachable = feature not in conv(H_off), decided by the reachability LP."""
    return np.array([loc.reachable(H[i])[0] for i in range(len(H))])


def main():
    spec = get("VanDerPol")
    X = spec.domain
    N = ReLUNetwork.from_onnx(f"{RES}/vanderpol_N.onnx")
    rng = np.random.default_rng(0)

    candidates = {
        "corner [-3,-2]^2":   Box(np.array([-3.0, -3.0]), np.array([-2.0, -2.0])),
        "centre [-.5,.5]^2":  Box(np.array([-0.5, -0.5]), np.array([0.5, 0.5])),
        "mid box [0,1]x[-1,0]": Box(np.array([0.0, -1.0]), np.array([1.0, 0.0])),
        "edge [-3,-2]x[-1,1]": Box(np.array([-3.0, -1.0]), np.array([-2.0, 1.0])),
        "left band [-3,-2]xY": Box(np.array([-3.0, -3.0]), np.array([-2.0, 3.0])),
    }
    print(f"{'region':22s} | reach_exact | reach_IBP | gap | |H_off|dense", flush=True)
    for name, R in candidates.items():
        off = complement(X, [R])
        Hr = N.features(sample_region([R], 400, rng))
        loc = LocalitySet(int(N.n_L))
        for h in N.features(sample_region(off, 1000, rng)):
            loc.add(h)
        r_exact = float(reach_hull(loc, Hr).mean())
        r_ibp = float(reach_boxes(Hr, ibp_feature_boxes(N, off)).mean())
        print(f"{name:22s} |    {r_exact:4.2f}     |   {r_ibp:4.2f}    | {r_exact-r_ibp:4.2f} "
              f"| {len(loc)} ({len(off)} off-boxes)", flush=True)


if __name__ == "__main__":
    main()
