"""B1 (warm start): the price of exact locality.

Trains the adapter under the locality projection, then continues from that point with the
projection off. The trainer never returns a state worse than its start, so the difference is a
lower bound on what locality costs. Reported together with the cold start of b1_capacity.py in
Table D.4.

Run:  python -u -m numerical.experiments.b1_capacity_warm
"""
from __future__ import annotations

import copy
import json
import os
import time
import warnings

import numpy as np
import torch

from numerical.models.networks import ReLUNetwork
from numerical.refinement.locality import LocalitySet
from numerical.refinement.refine import local_refine, sampled_max_error
from numerical.refinement.training import train_adapter
from numerical.systems.dynamics import get
from numerical.utils.geometry import Box

warnings.filterwarnings("ignore")
from numerical.paths import RESULTS as RES
CKPT = f"{RES}/b1_adapters"

BOXES = [(-2.5, -2.5), (-2.5, 2.5), (2.5, -2.5), (2.5, 2.5), (-2.5, -0.5)]
D, RESTARTS = 16, 4
TRAIN = dict(n_samples=4000, epochs=1500, patience=300, lr=1e-2, project_every=5)


def main():
    os.makedirs(CKPT, exist_ok=True)
    spec = get("VanDerPol")
    N = ReLUNetwork.from_onnx(f"{RES}/vanderpol_N.onnx")
    radius = np.array([0.5, 0.5])
    rows = []
    for cx, cy in BOXES:
        c = np.array([cx, cy])
        R = Box(c - radius, c + radius)
        tag = f"{cx}_{cy}".replace(".", "p").replace("-", "m")
        t0 = time.time()

        base_err = sampled_max_error(N, None, spec.f, [R], n=4000)
        res = local_refine(N, spec.f, spec.domain, [R], d=D, seed=0, restarts=RESTARTS,
                           train_kwargs=TRAIN, max_rounds=20, oracle_time_limit=60.0)
        constrained = res.max_error
        torch.save(res.adapter.state_dict(), f"{CKPT}/adapter_{tag}.pt")


        warm = copy.deepcopy(res.adapter)
        train_adapter(N, warm, spec.f, [R], LocalitySet(N.n_L), seed=0, **TRAIN)
        warm_err = sampled_max_error(N, warm, spec.f, [R], n=4000)

        price = constrained - warm_err
        rows.append(dict(box=[cx, cy], base_sampled=base_err, constrained_sampled=constrained,
                         warm_unconstrained=warm_err, price_of_locality=price,
                         converged=bool(res.converged), rounds=int(res.rounds),
                         seconds=round(time.time() - t0, 1)))
        print(f"  box {str([cx,cy]):14s} base={base_err:.4f}  constrained={constrained:.4f}  "
              f"warm={warm_err:.4f}  price={price:+.4f}  conv={res.converged}", flush=True)
        json.dump(rows, open(f"{RES}/b1_capacity_warm.json", "w"), indent=2)
    print("saved -> b1_capacity_warm.json (+ adapters in b1_adapters/)", flush=True)


if __name__ == "__main__":
    main()
