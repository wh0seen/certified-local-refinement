"""How the two costs scale with the size of the base network.

Every experiment in this paper uses a [24,24] base network, so the enclosure study varies the input
dimension with the architecture held fixed. This varies the architecture instead, on Van der Pol in
two dimensions, and separates the two costs a refinement pays: the separation oracle, which is the
method's own, and the certifier, which it rides on. The separation program carries one binary per
unstable ReLU, so the oracle is expected to be the sensitive one.

One round of the loop runs one mixed-integer program per adapter neuron per off-region box, so a
round is 16 times the number of complement boxes, not a single solve. Timings below are per round.

The base network is retrained at each size, so the certified bounds are not comparable across rows.
Each row is a different approximation of the same field. The comparable quantities are the costs,
the solve counts and the size of the working set.

All sizes run in one sequential session, one at a time, so the wall-clock figures are comparable.

Run:  python -u -m numerical.experiments.d6_netsize [width ...]
"""
from __future__ import annotations

import contextlib
import io
import json
import os
import sys
import time
import warnings

import numpy as np
import torch

from certified_neural_approximations import dynamics as dyn_mod
from certified_neural_approximations.train_nn import train_nn
from numerical.certification.boxcert import build_certificate
from numerical.models.networks import ReLUNetwork
from numerical.paths import RESULTS as RES
from numerical.refinement.oracle import _BoxModel
from numerical.refinement.refine import local_refine
from numerical.systems.dynamics import wrap
from numerical.utils.geometry import Box, complement

warnings.filterwarnings("ignore")
WIDTHS = [16, 24, 48]
NDIV = 6
EPOCHS = 4000
ORACLE_LIMIT = 60.0


def export_onnx(net, path, dim):
    seq = net.to_torch().float()
    dummy = torch.randn(1, dim, dtype=torch.float32)
    with contextlib.redirect_stdout(io.StringIO()):
        torch.onnx.export(seq, dummy, path, input_names=["input"], output_names=["output"],
                          dynamic_axes={"input": {0: "b"}, "output": {0: "b"}}, dynamo=False)


def corner_R(domain: Box, side: float = 1.0) -> Box:
    lo = domain.lo.copy()
    return Box(lo, np.minimum(lo + side, domain.hi))


def binaries(net: ReLUNetwork, boxes) -> float:
    """Mean number of unstable ReLUs, the binaries a separation program branches on."""
    counts = []
    for b in boxes:
        m = _BoxModel(net, b)
        counts.append(sum(int((d >= 0).sum()) for d in m.delta_of))
    return float(np.mean(counts))


def run(width: int, limit: float = ORACLE_LIMIT) -> dict:
    arch = [width, width]
    dyn = dyn_mod.VanDerPolOscillator(); dyn.hidden_sizes = arch
    spec = wrap(dyn)
    dom = spec.domain
    print(f"\n=== [{width},{width}] ===", flush=True)

    path = f"{RES}/d6_vdp_{width}.onnx"
    cpath = f"{RES}/d6_cert_{width}.json"
    if os.path.exists(path) and os.path.exists(cpath):
        net = ReLUNetwork.from_onnx(path)
        c = json.load(open(cpath))
        t_train, t_cert, q_cert, eps_max, n_boxes = (c["train_seconds"], c["cert_seconds"],
                                                     c["cert_queries"], c["eps_C"], c["n_boxes"])
        print(f"  reusing trained network and certificate: eps_C = {eps_max:.4f}, "
              f"{q_cert} queries, {t_cert:.0f}s", flush=True)
    else:
        t0 = time.time()
        torch.manual_seed(0)
        with contextlib.redirect_stdout(io.StringIO()):
            net = ReLUNetwork.from_torch(train_nn(dynamics_model=dyn, num_epochs=EPOCHS))
        export_onnx(net, path, dom.dim)
        t_train = time.time() - t0
        print(f"  trained in {t_train:.0f}s", flush=True)
        t0 = time.time()
        cert = build_certificate(path, spec.dyn, dom, NDIV, f=spec.f, net_eval=net.forward)
        eps = np.array([b.eps_B for b in cert["boxes"]])
        t_cert = time.time() - t0
        q_cert = int(cert.get("solves", 0)); eps_max = float(eps.max()); n_boxes = len(eps)
        json.dump(dict(train_seconds=round(t_train,1), cert_seconds=round(t_cert,1),
                       cert_queries=q_cert, eps_C=eps_max, n_boxes=n_boxes),
                  open(cpath,"w"), indent=2)
        print(f"  base certificate: {n_boxes} boxes, eps_C = {eps_max:.4f}, "
              f"{q_cert} queries, {t_cert:.0f}s", flush=True)

    R = corner_R(dom)
    off = complement(dom, [R])
    nb = binaries(net, off)

    t0 = time.time()
    try:
        res = local_refine(net, spec.f, dom, [R], d=16, seed=0, restarts=1,
                           train_kwargs=dict(n_samples=4000, epochs=1000, patience=200, lr=1e-2,
                                             project_every=5),
                           max_rounds=20, oracle_time_limit=limit)
    except RuntimeError as e:
        t_enc = time.time() - t0
        print(f"  enclosure ABORTED after {t_enc:.0f}s at a {limit:.0f}s per-solve budget: {e}",
              flush=True)
        return dict(width=width, relus=2 * width, mean_binaries=nb, train_seconds=t_train,
                    n_boxes=n_boxes, eps_C=eps_max, cert_queries=q_cert, cert_seconds=t_cert,
                    oracle_limit=limit, enclosure_seconds=round(t_enc, 1),
                    aborted=True, reason=str(e))
    t_enc = time.time() - t0
    rng = np.random.default_rng(0)
    H = net.features(rng.uniform(R.lo, R.hi, size=(2000, dom.dim)))
    reach = float(np.mean([res.loc.reachable(H[i])[0] for i in range(len(H))]))
    print(f"  enclosure: {res.rounds} rounds, |H_off| = {res.n_constraints}, "
          f"{t_enc:.0f}s ({t_enc/max(res.rounds,1):.1f} s/round), reach {reach:.3f}, "
          f"mean binaries {nb:.1f}", flush=True)

    return dict(width=width, relus=2 * width, mean_binaries=nb,
                train_seconds=round(t_train, 1), oracle_limit=limit, aborted=False,
                n_boxes=n_boxes, eps_C=eps_max,
                cert_queries=q_cert, cert_seconds=round(t_cert, 1),
                enclosure_solves=int(res.rounds), n_constraints=int(res.n_constraints),
                enclosure_seconds=round(t_enc, 1),
                seconds_per_round=round(t_enc / max(res.rounds, 1), 1),
                milp_per_round=int(16 * len(off)),
                reach=reach, converged=bool(res.converged))


def main():
    argv = sys.argv[1:]
    limit = ORACLE_LIMIT
    if "--limit" in argv:
        k = argv.index("--limit"); limit = float(argv[k + 1]); del argv[k:k + 2]
    widths = [int(x) for x in argv] or WIDTHS
    rows = []
    for w in widths:
        rows.append(run(w, limit))
        json.dump(rows, open(f"{RES}/d6_netsize_{int(limit)}s.json", "w"), indent=2)
    print("\nwidth  ReLUs  binaries  rounds  s/round  cert q  cert s", flush=True)
    for r in rows:
        if r.get("aborted"):
            print(f"  {r['width']:3d}  {r['relus']:5d}  {r['mean_binaries']:8.1f}  "
                  f"  ABORTED at a {r['oracle_limit']:.0f}s per-solve budget", flush=True)
            continue
        print(f"  {r['width']:3d}  {r['relus']:5d}  {r['mean_binaries']:8.1f}  "
              f"{r['enclosure_solves']:6d}  {r['seconds_per_round']:7.1f}  "
              f"{r['cert_queries']:6d}  {r['cert_seconds']:6.0f}", flush=True)
    print("saved -> d6_netsize.json", flush=True)


if __name__ == "__main__":
    main()
