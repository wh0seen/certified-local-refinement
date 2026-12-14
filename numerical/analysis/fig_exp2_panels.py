"""Exp-2 geometric figure: the minimax drawdown as 4 cumulative post-refinement panels.

Panel k (k=1..4) shows the whole domain after Algorithm 1 has refined the k worst boxes (the corners):
  - the base network's linear-region tiling (grey);
  - the certified per-box bound eps_B as a heatmap (cools corner-by-corner, shared colour scale);
  - the adapter hyperplanes added so far (red, each local to its corner) -- the new partitioning;
  - the box refined this round (dashed outline);
  - the certified global bound eps_C for that round (title).
Maps to Algorithm 1 and the staircase figure: attack the worst box, locally, and eps_C falls.

Reads exp2_final.json (order, per-round certified profiles, per-corner N') + the base/corner ONNX.
Run:  python -u -m numerical.analysis.fig_exp2_panels
"""
from __future__ import annotations

import json

import numpy as np
import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams["pdf.fonttype"] = 42
matplotlib.rcParams["ps.fonttype"] = 42
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

from numerical.models.networks import ReLUNetwork

from numerical.paths import RESULTS as RES

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["DejaVu Serif"], "mathtext.fontset": "dejavuserif",
    "font.size": 9, "axes.linewidth": 0.6, "xtick.direction": "in", "ytick.direction": "in",
    "xtick.major.size": 2.5, "ytick.major.size": 2.5,
})


def hidden_preacts(net, pts):
    a = np.atleast_2d(pts); out = []
    for k in range(net.L):
        z = a @ net.W[k].T + net.b[k]
        out.append(z); a = np.maximum(z, 0.0)
    return out


def eps_grid(centers, eps, radius):
    xs = np.unique(np.round(centers[:, 0], 6)); ys = np.unique(np.round(centers[:, 1], 6))
    C = np.full((len(xs), len(ys)), np.nan)
    for k, (cx, cy) in enumerate(centers):
        C[np.argmin(np.abs(xs - cx)), np.argmin(np.abs(ys - cy))] = eps[k]
    xe = np.r_[xs[0]-radius[0], (xs[:-1]+xs[1:])/2, xs[-1]+radius[0]]
    ye = np.r_[ys[0]-radius[1], (ys[:-1]+ys[1:])/2, ys[-1]+radius[1]]
    return xe, ye, C


def draw_pwa(ax, fields_fn, xlim, ylim, res, color, lw):
    xs = np.linspace(*xlim, res); ys = np.linspace(*ylim, res)
    XX, YY = np.meshgrid(xs, ys)
    pts = np.stack([XX.ravel(), YY.ravel()], 1)
    for Z in fields_fn(pts):
        for j in range(Z.shape[1]):
            ax.contour(XX, YY, Z[:, j].reshape(res, res), levels=[0], colors=color,
                       linewidths=lw, alpha=0.9)


def main():
    d = json.load(open(f"{RES}/exp2_final.json"))
    order = d["order"]; profiles = d["profiles"]; stair = d["stair"]
    centers = np.array(d["centers"]); radius = np.array(d["radius"])
    results = {r["i"]: r for r in d["results"]}
    N = ReLUNetwork.from_onnx(f"{RES}/vanderpol_N.onnx")
    nL = N.n_L

    adapters = {}
    for i in order:
        Np = ReLUNetwork.from_onnx(f"{RES}/{results[i]['onnx']}")
        adapters[i] = (Np.W[N.L][nL:, :], Np.b[N.L][nL:])

    lo = centers.min(0) - radius; hi = centers.max(0) + radius
    xdom = (lo[0], hi[0]); ydom = (lo[1], hi[1])
    vmax = float(np.max(profiles[0]))

    fig, axes = plt.subplots(1, 4, figsize=(9.4, 2.6))
    pc = None
    for k, ax in enumerate(axes):
        xe, ye, C = eps_grid(centers, np.array(profiles[k + 1]), radius)
        pc = ax.pcolormesh(xe, ye, C.T, cmap="YlOrRd", vmin=0, vmax=vmax, alpha=0.7,
                           edgecolors="0.6", linewidth=0.25, shading="flat")
        draw_pwa(ax, lambda pts: hidden_preacts(N, pts), xdom, ydom, 300, "0.68", 0.25)
        for j in range(k + 1):
            i = order[j]; Wd, bd = adapters[i]
            c = centers[i]; blo, bhi = c - radius, c + radius
            draw_pwa(ax, lambda pts, Wd=Wd, bd=bd: [N.features(pts) @ Wd.T + bd],
                     (blo[0], bhi[0]), (blo[1], bhi[1]), 240, "#d62728", 1.2)
        ci = centers[order[k]]; blo, bhi = ci - radius, ci + radius
        ax.add_patch(Rectangle((blo[0], blo[1]), bhi[0]-blo[0], bhi[1]-blo[1], fill=False,
                               ec="#1f77b4", lw=1.4, ls=(0, (4, 2)), zorder=6))
        ax.set_xlim(xdom); ax.set_ylim(ydom); ax.set_aspect("equal")
        ax.set_title(rf"$k={k+1}$ corrected:  $\varepsilon_{{\mathcal{{C}}}}={stair[k+1]:.2f}$",
                     fontsize=8.5)
        ax.set_xlabel(r"$x_1$")
        ax.set_ylabel(r"$x_2$") if k == 0 else ax.set_yticklabels([])

    cb = fig.colorbar(pc, ax=axes, fraction=0.010, pad=0.012)
    cb.set_label(r"$\varepsilon_B$")
    fig.savefig(f"{RES}/fig_exp2_panels.pdf", bbox_inches="tight")
    fig.savefig(f"{RES}/fig_exp2_panels.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"eps_C per round: {['%.3f' % s for s in stair]}", flush=True)
    print("wrote fig_exp2_panels.{pdf,png}", flush=True)


if __name__ == "__main__":
    main()
