"""The worst-first loop end to end on a three-dimensional system.

Proposition 1's loop is demonstrated on Van der Pol only. The rows of the breadth sweep are single
refinements, not loops. This runs the full loop on SteamGovernor over its 3x3x3 certificate, taking
the worst box as R at each step and certifying the footprint after each correction.

It also records both footprint rules. The implementation re-certifies every box that intersects R, which on a
3x3x3 grid is 8 to 27 boxes because a coarse grid leaves every box adjacent to most of the others.
Corollary A.2 shows only boxes overlapping the interior of R can change, which for a single-box R is
that box alone. Both numbers are reported so the cost of the conservative rule is visible.

Run:  python -u -m numerical.experiments.d5_loop3d [n_steps]
"""
from __future__ import annotations

import json
import sys
import time
import warnings

import numpy as np
import torch

from numerical.certification.boxcert import BoxCertifier, CertBox, _box_hi, build_certificate
from numerical.experiments.b2_interior import export_onnx
from numerical.experiments.d2_locality_verify import _adapter_of
from numerical.models.networks import ReLUNetwork
from numerical.paths import RESULTS as RES
from numerical.refinement.refine import local_refine
from certified_neural_approximations import dynamics as dyn_mod
from numerical.systems.dynamics import wrap
from numerical.refinement.training import sample_region
from numerical.utils.geometry import Box, complement

warnings.filterwarnings("ignore")
SYSTEM = "SteamGovernor"
NDIV = 3
HI_SCALE, HI_FLOOR = 1.6, 0.03


def compose(base: ReLUNetwork, blocks) -> ReLUNetwork:
    """N + sum_k Phi_k as one network: the adapter blocks side by side in one added layer (Prop. A.1).

    Every adapter reads the same frozen features h_L, so the added layer carries h_L through an
    identity block and each adapter's rows beneath it, and the readout gains one column block per
    adapter.
    """
    nL = base.hidden_sizes[base.L - 1]
    W_add = [np.eye(nL)] + [b[1] for b in blocks]
    b_add = [np.zeros(nL)] + [b[2] for b in blocks]
    W_out = np.hstack([base.W[base.L]] + [b[0] for b in blocks])
    weights = list(base.W[:base.L]) + [np.vstack(W_add), W_out]
    biases = list(base.b[:base.L]) + [np.concatenate(b_add), base.b[base.L]]
    return ReLUNetwork(weights, biases)


def main():
    n_steps = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    dyn = getattr(dyn_mod, SYSTEM)(); dyn.hidden_sizes = [24, 24]
    spec = wrap(dyn)
    dom = spec.domain
    npath = f"{RES}/exp4_{spec.name}_N.onnx"
    net = ReLUNetwork.from_onnx(npath)
    print(f"{spec.name} ({dom.dim}D), base network reused from the breadth sweep", flush=True)

    t0 = time.time()
    cert = build_certificate(npath, spec.dyn, dom, NDIV, f=spec.f, net_eval=net.forward)
    boxes = cert["boxes"]
    eps = np.array([b.eps_B for b in boxes])
    print(f"base certificate: {len(boxes)} boxes, eps_C = {eps.max():.4f}  [{time.time()-t0:.0f}s]",
          flush=True)

    centers = np.array([b.center for b in boxes])
    radius = np.asarray(boxes[0].radius)
    stair = [float(eps.max())]
    steps = []
    cur = list(boxes)
    blocks = []

    for k in range(n_steps):
        e = np.array([b.eps_B for b in cur])
        i = int(np.argmax(e))
        B = Box(centers[i] - radius, centers[i] + radius)
        print(f"\nstep {k+1}: worst box {centers[i].tolist()}  eps_B = {e[i]:.4f}", flush=True)

        ts = time.time()
        torch.manual_seed(0)
        res = local_refine(net, spec.f, dom, [B], d=16, seed=0, restarts=4,
                           train_kwargs=dict(n_samples=4000, epochs=1500, patience=300, lr=1e-2,
                                             project_every=5),
                           max_rounds=20, oracle_time_limit=60.0)
        if not res.converged:
            print("  loop did not converge, stopping (acceptance rule of Remark B.1)", flush=True)
            break


        blocks.append(_adapter_of(net, res.unfolded))
        Nprime = compose(net, blocks)
        pp = f"{RES}/d5_Nprime_step{k+1}.onnx"
        export_onnx(Nprime, pp, dom.dim)


        meets = [j for j, b in enumerate(cur) if b.meets([B])]
        strict = [j for j in meets
                  if np.all(np.abs(centers[j] - centers[i]) < 2 * radius - 1e-9)]
        certP = BoxCertifier(pp, spec.dyn)
        new = list(cur)
        for j in meets:
            hi = _box_hi(Nprime.forward, spec.f, centers[j], radius, HI_SCALE, HI_FLOOR)
            eb = certP.box_bound(centers[j], radius, hi)
            new[j] = CertBox(centers[j], radius, float(eb) if eb is not None else float(hi))
        off = complement(dom, [B])
        off_pts = sample_region(off, 4000, np.random.default_rng(1))
        resid = float(np.max(np.abs(res.adapter.phi_np(net, off_pts))))

        off_all = complement(dom, [Box(centers[int(t["idx"])] - radius, centers[int(t["idx"])] + radius)
                                   for t in steps] + [B])
        pts_all = sample_region(off_all, 4000, np.random.default_rng(2))
        resid_all = float(np.max(np.abs(Nprime.forward(pts_all) - net.forward(pts_all))))
        cur = new
        ec = max(b.eps_B for b in cur)
        if ec > stair[-1] + 1e-9:
            raise RuntimeError(f"eps_C rose {stair[-1]:.4f} -> {ec:.4f}, which Proposition 1 forbids")
        stair.append(float(ec))
        secs = time.time() - ts
        print(f"  corrected {e[i]:.4f} -> {cur[i].eps_B:.4f}   eps_C {stair[-2]:.4f} -> {ec:.4f}",
              flush=True)
        print(f"  footprint: {len(meets)} boxes re-verified (conservative), "
              f"{len(strict)} strictly needed, {certP.solves} queries, "
              f"off-R residual {resid:.2e}, composed {resid_all:.2e}  [{secs:.0f}s]", flush=True)
        steps.append(dict(step=k + 1, box=centers[i].tolist(), eps_before=float(e[i]),
                          eps_after=float(cur[i].eps_B), eps_C=float(ec),
                          idx=int(i), residual_composed=resid_all,
                          footprint_meets=len(meets), footprint_strict=len(strict),
                          queries=int(certP.solves), rounds=int(res.rounds),
                          residual_offR=resid, err_on_R=float(res.max_error), seconds=round(secs, 1)))

    out = dict(system=spec.name, dim=int(dom.dim), n_boxes=len(boxes), ndiv=NDIV,
               stair=stair, steps=steps, centers=centers.tolist(), radius=radius.tolist(),
               eps_before=[float(b.eps_B) for b in boxes],
               eps_after=[float(b.eps_B) for b in cur],
               total_seconds=round(time.time() - t0, 1))
    json.dump(out, open(f"{RES}/d5_loop3d.json", "w"), indent=2)
    print(f"\nstaircase: {[round(x,4) for x in stair]}", flush=True)
    print(f"saved -> d5_loop3d.json  [{time.time()-t0:.0f}s total]", flush=True)


if __name__ == "__main__":
    main()
