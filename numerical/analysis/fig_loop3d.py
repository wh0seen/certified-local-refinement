"""Locality in three dimensions, shown on a slice of the domain.

The same picture as the Van der Pol before/after panels, for a system whose domain cannot be drawn.
We cut the domain at the third coordinate of the corrected box and draw, on that plane, the
piecewise-affine tiling of the base network as the zero level sets of its hidden pre-activations, the
certificate boxes shaded by their certified bound, and the selected region outlined. The right
panel adds the adapter's own zero level sets in red. They appear only inside the region.

Run:  python -u -m numerical.analysis.fig_loop3d
"""
from __future__ import annotations

import json

import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams["pdf.fonttype"] = 42
matplotlib.rcParams["ps.fonttype"] = 42
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

from numerical.models.networks import ReLUNetwork
from numerical.paths import RESULTS as RES

plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7,
                     "ytick.labelsize": 7})
RES_GRID = 420


def hidden_preacts(net, pts):
    a = np.atleast_2d(pts); out = []
    for k in range(net.L):
        z = a @ net.W[k].T + net.b[k]
        out.append(z); a = np.maximum(z, 0.0)
    return out


def main():
    d = json.load(open(f"{RES}/d5_loop3d.json"))
    c = np.array(d["centers"]); rad = np.asarray(d["radius"])
    before = np.array(d["eps_before"]); after = np.array(d["eps_after"])
    step = d["steps"][0]
    box = np.array(step["box"])

    N = ReLUNetwork.from_onnx(f"{RES}/exp4_SteamGovernor_N.onnx")
    Np = ReLUNetwork.from_onnx(f"{RES}/d5_Nprime_step1.onnx")
    nL = N.hidden_sizes[N.L - 1]
    W_down = Np.W[N.L][nL:, :]; b_down = Np.b[N.L][nL:]


    lo, hi = box - rad, box + rad
    gg = np.linspace(lo[0], hi[0], 160), np.linspace(lo[1], hi[1], 160)
    A, Bb = np.meshgrid(*gg)
    def active(z):
        q = np.stack([A.ravel(), Bb.ravel(), np.full(A.size, z)], 1)
        return float(((N.features(q) @ W_down.T + b_down) > 0).any(1).mean())
    cand = np.linspace(lo[2], hi[2], 21)[1:-1]
    z0 = float(cand[int(np.argmax([active(z) for z in cand]))])
    print(f"slice chosen at x_3 = {z0:.3f}, correction covers "
          f"{100*active(z0):.0f} percent of the cross-section", flush=True)

    sl = np.where(np.abs(c[:, 2] - z0) <= rad[2] + 1e-9)[0]
    xs, ys = np.unique(c[sl, 0]), np.unique(c[sl, 1])
    xlim = (xs[0] - rad[0], xs[-1] + rad[0])
    ylim = (ys[0] - rad[1], ys[-1] + rad[1])
    vmax = float(before.max())

    gx = np.linspace(*xlim, RES_GRID); gy = np.linspace(*ylim, RES_GRID)
    XX, YY = np.meshgrid(gx, gy)
    pts = np.stack([XX.ravel(), YY.ravel(), np.full(XX.size, z0)], 1)
    base_fields = hidden_preacts(N, pts)
    adapter_field = N.features(pts) @ W_down.T + b_down

    def cells(vals):
        M = np.full((len(ys), len(xs)), np.nan)
        for k in sl:
            M[np.argmin(np.abs(ys - c[k, 1])), np.argmin(np.abs(xs - c[k, 0]))] = vals[k]
        xe = np.r_[xs - rad[0], xs[-1] + rad[0]]
        ye = np.r_[ys - rad[1], ys[-1] + rad[1]]
        return xe, ye, M

    fig, axes = plt.subplots(1, 2, figsize=(5.6, 2.7), constrained_layout=True)
    for ax, vals, add_adapter in [(axes[0], before, False), (axes[1], after, True)]:
        xe, ye, M = cells(vals)
        pc = ax.pcolormesh(xe, ye, M, cmap="YlOrRd", vmin=0, vmax=vmax, alpha=0.7,
                           edgecolors="0.6", linewidth=0.3, shading="flat")
        for Z in base_fields:
            for j in range(Z.shape[1]):
                ax.contour(XX, YY, Z[:, j].reshape(RES_GRID, RES_GRID), levels=[0],
                           colors="0.35", linewidths=0.35, alpha=0.85)
        if add_adapter:
            for j in range(adapter_field.shape[1]):
                ax.contour(XX, YY, adapter_field[:, j].reshape(RES_GRID, RES_GRID), levels=[0],
                           colors="red", linewidths=0.9, alpha=0.95)
        ax.add_patch(Rectangle((box[0] - rad[0], box[1] - rad[1]), 2 * rad[0], 2 * rad[1],
                               fill=False, ec="#1f77b4", lw=1.6, ls=(0, (4, 2)), zorder=6))
        ax.set_xlim(*xlim); ax.set_ylim(*ylim)
        ax.set_xlabel("$x_1$")
    axes[0].set_ylabel("$x_2$")
    axes[1].set_yticklabels([])
    fig.colorbar(pc, ax=axes, shrink=0.9, label=r"certified $\varepsilon_B$")
    for ext, kw in [("pdf", {}), ("png", {"dpi": 200})]:
        fig.savefig(f"{RES}/fig_loop3d.{ext}", bbox_inches="tight", **kw)
    fired = int(((N.features(pts) @ W_down.T + b_down) > 0).any(0).sum())
    print(f"saved -> fig_loop3d.pdf  (slice x_3={z0:.3f}, {len(sl)} boxes, "
          f"{fired} of {W_down.shape[0]} adapter neurons active on this slice)", flush=True)


if __name__ == "__main__":
    main()
