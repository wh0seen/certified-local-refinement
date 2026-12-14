"""Exp-1 figures: PWA tiling + certified per-box error + selected region, before/zoom/after.

Three SEPARATE PDFs (no titles/subcaptions baked in -- those go in LaTeX \\subfloat):
  fig_exp1_before.pdf : full domain, PWA tiling of N + certificate boxes coloured by certified
                        eps_B + R outlined;
  fig_exp1_zoom.pdf   : zoom into R, boxes and PWA cells up close;
  fig_exp1_after.pdf  : zoom into R after refinement -- PWA of N (grey) + the adapter's new
                        hyperplanes (red, only inside R) + the reduced certified eps_B, with the
                        eps_B colourbar.

Region boundaries are the exact 0-level sets of the hidden pre-activations (the active-region view
of Jouret et al., arXiv:2312.11352). Also writes .png previews.

Run:  python -u -m numerical.analysis.fig_pwa
"""
from __future__ import annotations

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
    return xe, ye, C, (xe[0], xe[-1]), (ye[0], ye[-1])


def main():
    d = np.load(f"{RES}/exp1_vanderpol.npz")
    c = np.load(f"{RES}/exp1_vanderpol_cert.npz")
    N = ReLUNetwork.from_onnx(f"{RES}/vanderpol_N.onnx")
    Np = ReLUNetwork.from_onnx(f"{RES}/vanderpol_Nprime.onnx")
    nL = N.n_L
    W_down = Np.W[N.L][nL:, :]; b_down = Np.b[N.L][nL:]
    Rlo, Rhi = d["R_lo"], d["R_hi"]

    xe, ye, C_base, xdom, ydom = eps_grid(c["centers"], c["eps_B_base"], c["radius"])
    _, _, C_after, _, _ = eps_grid(c["centers"], c["eps_B_after"], c["radius"])
    vmax = float(np.nanmax(C_base))

    def base_fields(pts):
        return hidden_preacts(N, pts)

    def adapter_fields(pts):
        return [N.features(pts) @ W_down.T + b_down]

    def draw_pwa(ax, fields_fn, xlim, ylim, res, color, lw):
        xs = np.linspace(*xlim, res); ys = np.linspace(*ylim, res)
        XX, YY = np.meshgrid(xs, ys)
        pts = np.stack([XX.ravel(), YY.ravel()], 1)
        for Z in fields_fn(pts):
            for j in range(Z.shape[1]):
                ax.contour(XX, YY, Z[:, j].reshape(res, res), levels=[0],
                           colors=color, linewidths=lw, alpha=0.9)

    def region_outline(ax):
        ax.add_patch(Rectangle((Rlo[0], Rlo[1]), Rhi[0]-Rlo[0], Rhi[1]-Rlo[1],
                               fill=False, ec="#1f77b4", lw=1.6, ls=(0, (4, 2)), zorder=6))

    def panel(name, C, xlim, ylim, res, pwa_col, adapter, xlabel, ylabel, colorbar):
        fig, ax = plt.subplots(figsize=(2.7, 2.55))
        pc = ax.pcolormesh(xe, ye, C.T, cmap="YlOrRd", vmin=0, vmax=vmax, alpha=0.7,
                           edgecolors="0.6", linewidth=0.3, shading="flat")
        draw_pwa(ax, base_fields, xlim, ylim, res, pwa_col, 0.4)
        if adapter:
            draw_pwa(ax, adapter_fields, (Rlo[0], Rhi[0]), (Rlo[1], Rhi[1]), res, "#d62728", 0.9)
        region_outline(ax)
        ax.set_xlim(xlim); ax.set_ylim(ylim); ax.set_aspect("equal")
        if xlabel:
            ax.set_xlabel(r"$x_1$")
        if ylabel:
            ax.set_ylabel(r"$x_2$")
        if colorbar:
            cb = fig.colorbar(pc, ax=ax, fraction=0.046, pad=0.03); cb.set_label(r"$\varepsilon_B$")
        fig.savefig(f"{RES}/{name}.pdf", bbox_inches="tight")
        fig.savefig(f"{RES}/{name}.png", dpi=200, bbox_inches="tight")
        plt.close(fig)

    m = 0.15 * (Rhi - Rlo)
    zx = (Rlo[0]-m[0], Rhi[0]+m[0]); zy = (Rlo[1]-m[1], Rhi[1]+m[1])
    panel("fig_exp1_before", C_base, xdom, ydom, 420, "0.25", False, xlabel=True, ylabel=True, colorbar=False)
    panel("fig_exp1_zoom",   C_base, zx, zy,     360, "0.25", False, xlabel=True, ylabel=True, colorbar=False)
    panel("fig_exp1_after",  C_after, zx, zy,    360, "0.55", True,  xlabel=True, ylabel=True, colorbar=True)
    print("wrote fig_exp1_{before,zoom,after}.{pdf,png}", flush=True)


if __name__ == "__main__":
    main()
