"""Exp 4 breadth figure: per-box certificate reduction for the 2D benchmark systems, in parallel.

Each panel is one system's box certificate over its domain. A box is shaded by how much the local
refinement tightens its certified bound (white = unchanged and inherited, blue = tightened), with the
selected region R dashed. The reduction falls only on R's footprint, and every box outside R is
left exactly unchanged (residual 0), so the same locality and inheritance behavior is visible across
all systems at once.

Run:  python -u -m numerical.analysis.fig_exp4_panels
"""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams["pdf.fonttype"] = 42
matplotlib.rcParams["ps.fonttype"] = 42
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np

from numerical.paths import RESULTS as RES
SYS = ["JetEngine", "Exponential", "Sine2D"]

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["DejaVu Serif"], "mathtext.fontset": "dejavuserif",
    "font.size": 9, "axes.linewidth": 0.6, "xtick.direction": "in", "ytick.direction": "in",
    "xtick.major.size": 2.5, "ytick.major.size": 2.5,
})


def panel(ax, d, vmax, cmap, title):
    c = d["centers"]; r = np.asarray(d["radius"]); red = d["eps_before"] - d["eps_after"]
    Rlo, Rhi = d["R_lo"], d["R_hi"]
    Rmask = np.all((c - r <= Rhi + 1e-9) & (c + r >= Rlo - 1e-9), axis=1)
    for ci, ri in zip(c, red):
        ax.add_patch(Rectangle(ci - r, 2 * r[0], 2 * r[1],
                               facecolor=cmap(ri / vmax if vmax > 0 else 0.0),
                               edgecolor="0.8", lw=0.3))
    ax.add_patch(Rectangle(Rlo, Rhi[0] - Rlo[0], Rhi[1] - Rlo[1], fill=False,
                           edgecolor="k", lw=1.2, ls="--"))
    lo, hi = d["dom_lo"], d["dom_hi"]
    ax.set_xlim(lo[0], hi[0]); ax.set_ylim(lo[1], hi[1]); ax.set_aspect("equal")
    ax.set_xticks(np.round([lo[0], 0, hi[0]])); ax.set_yticks(np.round([lo[1], 0, hi[1]]))
    ax.set_xlabel(r"$x_1$"); ax.set_title(title, fontsize=9)
    n_off = int(np.sum(~Rmask)); n_off_changed = int(np.sum((np.abs(red) > 1e-6) & ~Rmask))
    ax.text(0.03, 0.97, f"off $R$: {n_off_changed}/{n_off} boxes changed", transform=ax.transAxes,
            va="top", ha="left", fontsize=7.0,
            bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="0.6", lw=0.4))


def main():
    data = {s: np.load(f"{RES}/exp4_{s}_map.npz") for s in SYS}
    vmax = max(float((d["eps_before"] - d["eps_after"]).max()) for d in data.values())
    cmap = plt.cm.Blues


    def rel(d):
        before = float(d["eps_before"].max())
        return (before - float(d["eps_after"].max())) / before if before > 0 else 0.0
    order = sorted(SYS, key=lambda s: -rel(data[s]))
    print("  panel order by relative reduction: "
          + ", ".join(f"{s} {100*rel(data[s]):.1f}%" for s in order), flush=True)

    fig, axes = plt.subplots(1, len(SYS), figsize=(7.0, 2.6))
    for ax, s in zip(axes, order):
        panel(ax, data[s], vmax, cmap, s)
    axes[0].set_ylabel(r"$x_2$")
    fig.subplots_adjust(left=0.06, right=0.9, wspace=0.16, bottom=0.16, top=0.9)
    cax = fig.add_axes([0.92, 0.18, 0.017, 0.66])
    sm = plt.cm.ScalarMappable(norm=plt.Normalize(0, vmax), cmap=cmap)
    cb = fig.colorbar(sm, cax=cax)
    cb.set_label(r"certificate reduction $-\Delta\varepsilon_B$", fontsize=8)
    fig.savefig(f"{RES}/fig_exp4_panels.pdf", bbox_inches="tight")
    fig.savefig(f"{RES}/fig_exp4_panels.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote fig_exp4_panels.{{pdf,png}} | vmax={vmax:.4f}", flush=True)


if __name__ == "__main__":
    main()
