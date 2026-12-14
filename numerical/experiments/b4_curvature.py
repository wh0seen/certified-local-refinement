"""B4: is the curvature floor of Proposition A.3 ever active?

Target f(x) = (4 x_1^2, 0) on [0,2]^2 with R = [0,1]^2, so kappa = 8 is exact rather than estimated.
Sweeps the adapter width d and compares the achieved error against the floor, with and without the
locality projection. Produces Table D.6.

Run:  python -u -m numerical.experiments.b4_curvature
"""
from __future__ import annotations

import json
import time
import warnings

import numpy as np
import torch
import torch.nn as nn

from numerical.models.adapter import BottleneckAdapter
from numerical.models.networks import ReLUNetwork
from numerical.refinement.locality import LocalitySet
from numerical.refinement.training import train_adapter
from numerical.refinement.floors import curvature_floor
from numerical.refinement.refine import local_refine, sampled_max_error
from numerical.utils.geometry import Box

warnings.filterwarnings("ignore")
from numerical.paths import RESULTS as RES

C = 4.0
KAPPA = 2.0 * C
X = Box(np.array([0.0, 0.0]), np.array([2.0, 2.0]))
R = Box(np.array([0.0, 0.0]), np.array([1.0, 1.0]))
SEG_X0 = np.array([0.0, 0.5])
SEG_U = np.array([1.0, 0.0])
SEG_T = 1.0
DS = [1, 2, 4, 8, 16]
TRAIN = dict(n_samples=4000, epochs=1200, patience=250, lr=1e-2, project_every=5)


def f(x: np.ndarray) -> np.ndarray:
    x = np.atleast_2d(np.asarray(x, dtype=float))
    return np.stack([C * x[:, 0] ** 2, np.zeros(len(x))], axis=1)


def train_loose_base(seed=0, width=8, epochs=400):
    """A deliberately coarse abstraction: small and briefly trained, so the piece count r stays low."""
    torch.manual_seed(seed)
    net = nn.Sequential(nn.Linear(2, width), nn.ReLU(), nn.Linear(width, width), nn.ReLU(),
                        nn.Linear(width, 2))
    opt = torch.optim.Adam(net.parameters(), lr=1e-2)
    rng = np.random.default_rng(seed)
    for _ in range(epochs):
        xb = torch.tensor(rng.uniform(X.lo, X.hi, size=(1024, 2)), dtype=torch.float32)
        yb = torch.tensor(f(xb.numpy()), dtype=torch.float32)
        loss = ((net(xb) - yb) ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step()
    return ReLUNetwork.from_torch(net.double())


def main():
    N = train_loose_base()
    base_err = sampled_max_error(N, None, f, [R], n=20000)
    print(f"base abstraction: sampled sup-error on R = {base_err:.4f}", flush=True)


    cf0 = curvature_floor(N, f, SEG_X0, SEG_U, SEG_T, d=1, kappa=KAPPA)
    print(f"certified kappa = {KAPPA:.1f}, pieces along segment r = {cf0.r}, "
          f"leading term kappa*T^2/16 = {KAPPA * SEG_T ** 2 / 16:.4f}", flush=True)

    rows = []
    for d in DS:
        t0 = time.time()
        cf = curvature_floor(N, f, SEG_X0, SEG_U, SEG_T, d=d, kappa=KAPPA)
        res = local_refine(N, f, X, [R], d=d, seed=0, restarts=2, train_kwargs=TRAIN,
                           max_rounds=20, oracle_time_limit=60.0)
        achieved = sampled_max_error(N, res.adapter, f, [R], n=20000)

        free = np.inf
        for k in range(2):
            a = BottleneckAdapter(N, d=d, seed=k)
            train_adapter(N, a, f, [R], LocalitySet(N.n_L), seed=k, **TRAIN)
            free = min(free, sampled_max_error(N, a, f, [R], n=20000))
        rows.append(dict(d=d, floor=cf.value, achieved=achieved, free=float(free),
                         price=float(achieved - free), r=int(cf.r),
                         ratio=achieved / cf.value if cf.value > 0 else float("inf"),
                         violates=bool(achieved < cf.value),
                         converged=bool(res.converged), seconds=round(time.time() - t0, 1)))
        r_ = rows[-1]
        print(f"  d={d:2d}  floor={cf.value:.4f}  constrained={achieved:.4f}  "
              f"free={free:.4f}  ratio={r_['ratio']:7.1f}x  "
              f"{'*** BELOW FLOOR ***' if r_['violates'] else ''}  [{r_['seconds']:.0f}s]", flush=True)
        json.dump(rows, open(f"{RES}/b4_curvature.json", "w"), indent=2)

    a = np.array([r["achieved"] for r in rows]); fr = np.array([r["free"] for r in rows])
    pred = ((DS[-1] + 1) / (DS[0] + 1)) ** 2
    print(f"  over d={DS[0]}..{DS[-1]} the bound predicts a factor {pred:.1f}; "
          f"constrained falls {a[0]:.4f}->{a[-1]:.4f} (factor {a[0]/a[-1]:.1f}), "
          f"free falls {fr[0]:.4f}->{fr[-1]:.4f} (factor {fr[0]/fr[-1]:.1f})", flush=True)
    print("saved -> b4_curvature.json", flush=True)


if __name__ == "__main__":
    main()
