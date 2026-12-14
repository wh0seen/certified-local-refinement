"""Figure 1: Van der Pol and Exponential side by side.

Four panels in one PDF:
  (a) Van der Pol, certificate of N: linear-region tiling (grey), boxes shaded by certified eps_B,
      selected region R dashed;
  (b) Van der Pol, N' zoomed on R: same view after the correction, the adapter's facets in red;
  (c) Exponential (interior region), certificate of N;
  (d) Exponential, N' zoomed on R.
Each system has its own colour scale (its bounds differ by an order of magnitude from the other's),
and Exponential's starts at 0.02 so that its small changes stay visible.
Facets are the exact 0-level sets of the hidden pre-activations.

Run:  python -u -m numerical.analysis.fig_main
"""
from __future__ import annotations

import numpy as np
import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams["pdf.fonttype"] = 42   # TrueType fonts, not Type 3
matplotlib.rcParams["ps.fonttype"] = 42
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import matplotlib.patheffects as pe

from numerical.models.networks import ReLUNetwork

from numerical.paths import RESULTS as RES

OUT = str(RES / "fig_main.pdf")

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["DejaVu Serif"], "mathtext.fontset": "dejavuserif",
    "font.size": 7.5, "axes.linewidth": 0.6, "xtick.direction": "in", "ytick.direction": "in",
    "xtick.major.size": 2.0, "ytick.major.size": 2.0, "axes.labelpad": 1.0,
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
    xe = np.r_[xs[0] - radius[0], (xs[:-1] + xs[1:]) / 2, xs[-1] + radius[0]]
    ye = np.r_[ys[0] - radius[1], (ys[:-1] + ys[1:]) / 2, ys[-1] + radius[1]]
    return xe, ye, C


def load(system):
    if system == "vdp":
        N = ReLUNetwork.from_onnx(f"{RES}/vanderpol_N.onnx")
        Np = ReLUNetwork.from_onnx(f"{RES}/vanderpol_Nprime.onnx")
        c = np.load(f"{RES}/exp1_vanderpol_cert.npz"); d = np.load(f"{RES}/exp1_vanderpol.npz")
        return N, Np, c["centers"], c["radius"], c["eps_B_base"], c["eps_B_after"], d["R_lo"], d["R_hi"]
    N = ReLUNetwork.from_onnx(f"{RES}/exp4_Exponential_N.onnx")
    Np = ReLUNetwork.from_onnx(f"{RES}/exp4_Exponential_Nprime.onnx")
    z = np.load(f"{RES}/exp4_Exponential_map.npz")
    return N, Np, z["centers"], z["radius"], z["eps_before"], z["eps_after"], z["R_lo"], z["R_hi"]


def draw_facets(ax, fields, xlim, ylim, res, color, lw, halo=False):
    xs = np.linspace(*xlim, res); ys = np.linspace(*ylim, res)
    XX, YY = np.meshgrid(xs, ys)
    pts = np.stack([XX.ravel(), YY.ravel()], 1)
    for Z in fields(pts):
        for j in range(Z.shape[1]):
            col = Z[:, j].reshape(res, res)
            if col.min() < 0 < col.max():
                cs = ax.contour(XX, YY, col, levels=[0], colors=color, linewidths=lw,
                                alpha=1.0 if halo else 0.9, zorder=7 if halo else 2)
                if halo:  # white outline keeps the red facets visible on red boxes
                    cs.set(path_effects=[pe.Stroke(linewidth=lw + 1.6, foreground="white"), pe.Normal()])


def pair(ax_full, ax_zoom, system, title, vmin):
    N, Np, centers, radius, e0, e1, Rlo, Rhi = load(system)
    nL = N.n_L
    W_down = Np.W[N.L][nL:, :]; b_down = Np.b[N.L][nL:]
    xe, ye, C0 = eps_grid(centers, e0, radius)
    _, _, C1 = eps_grid(centers, e1, radius)
    vmax = float(np.nanmax(C0))
    xdom = (xe[0], xe[-1]); ydom = (ye[0], ye[-1])
    m = 0.15 * (Rhi - Rlo)
    zx = (max(Rlo[0] - m[0], xdom[0]), min(Rhi[0] + m[0], xdom[1]))
    zy = (max(Rlo[1] - m[1], ydom[0]), min(Rhi[1] + m[1], ydom[1]))
    base = lambda p: hidden_preacts(N, p)
    adapter = lambda p: [N.features(p) @ W_down.T + b_down]

    def outline(ax):
        ax.add_patch(Rectangle((Rlo[0], Rlo[1]), Rhi[0] - Rlo[0], Rhi[1] - Rlo[1],
                               fill=False, ec="#1f77b4", lw=1.3, ls=(0, (4, 2)), zorder=6))

    for ax, C, xlim, ylim, grey, red in ((ax_full, C0, xdom, ydom, "0.3", False),
                                         (ax_zoom, C1, zx, zy, "0.55", True)):
        pc = ax.pcolormesh(xe, ye, C.T, cmap="YlOrRd", vmin=vmin, vmax=vmax, alpha=0.7,
                           edgecolors="0.6", linewidth=0.3, shading="flat")
        draw_facets(ax, base, xlim, ylim, 360, grey, 0.35)
        if red:
            draw_facets(ax, adapter, (Rlo[0], Rhi[0]), (Rlo[1], Rhi[1]), 360, "#c00000", 1.1, halo=True)
        outline(ax)
        ax.set_xlim(xlim); ax.set_ylim(ylim); ax.set_aspect("equal")
        ax.set_xlabel(r"$x_1$"); ax.set_ylabel(r"$x_2$")
    cb = ax_zoom.figure.colorbar(pc, ax=ax_zoom, fraction=0.046, pad=0.04)
    cb.set_label(r"$\varepsilon_B$"); cb.ax.tick_params(labelsize=6.5)
    ax_full.set_title(title + r", $\mathcal{N}$", fontsize=7.5, pad=3)
    ax_zoom.set_title(title + r", $\mathcal{N}'$ on $\mathcal{R}$", fontsize=7.5, pad=3)


def main():
    fig, axes = plt.subplots(1, 4, figsize=(7.0, 1.95), constrained_layout=True)
    pair(axes[0], axes[1], "vdp", "Van der Pol", 0.0)
    pair(axes[2], axes[3], "exp", "Exponential", 0.02)  # smallest eps_B is 0.026
    for ax, lab in zip(axes, "abcd"):
        ax.text(0.5, -0.30, f"({lab})", transform=ax.transAxes, ha="center", va="top", fontsize=7.5)
    fig.savefig(OUT, bbox_inches="tight", pad_inches=0.01)
    fig.savefig(OUT.replace(".pdf", ".png"), dpi=200, bbox_inches="tight", pad_inches=0.01)
    print("wrote", OUT, flush=True)


if __name__ == "__main__":
    main()
