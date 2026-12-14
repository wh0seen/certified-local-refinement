"""Exp-5 figure: per-box change in the certified bound, Delta eps_B = eps_B(after) - eps_B(base),
over the 6x6 grid of Van der Pol. Local refinement (ours) moves only the footprint of R and leaves
the other 32 boxes EXACTLY unchanged (Delta = 0); the global and last-layer fine-tunes rewrite the
whole certificate and worsen most boxes off R. Diverging colour: blue = tighter, red = looser.

Run:  python -u -m numerical.analysis.fig_exp5_regression
"""
from __future__ import annotations

import json

import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams["pdf.fonttype"] = 42
matplotlib.rcParams["ps.fonttype"] = 42
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.colors import TwoSlopeNorm
import numpy as np

from numerical.paths import RESULTS as RES

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["DejaVu Serif"], "mathtext.fontset": "dejavuserif",
    "font.size": 9, "axes.linewidth": 0.6, "xtick.direction": "in", "ytick.direction": "in",
    "xtick.major.size": 2.5, "ytick.major.size": 2.5,
})


def panel(ax, centers, radius, delta, Rmask, R, norm, cmap, title):
    n_off = int(np.sum(~Rmask))
    n_off_changed = int(np.sum((np.abs(delta) > 1e-6) & ~Rmask))
    for c, dv in zip(centers, delta):
        ax.add_patch(Rectangle(c - radius, 2 * radius[0], 2 * radius[1],
                               facecolor=cmap(norm(dv)), edgecolor="0.75", lw=0.3))

    lim = max(abs(norm.vmin), abs(norm.vmax))
    for c, dv, inR in zip(centers, delta, Rmask):
        if inR:
            txt = f"{dv:+.2f}"
            if txt in ("+0.00", "-0.00"):
                txt = "0.00"
            ax.text(c[0], c[1], txt, ha="center", va="center", fontsize=6.0,
                    color="white" if abs(dv) > 0.55 * lim else "0.15")
    (Rlo, Rhi) = R
    ax.add_patch(Rectangle(Rlo, Rhi[0] - Rlo[0], Rhi[1] - Rlo[1], fill=False,
                           edgecolor="k", lw=1.3, ls="--"))
    ax.set_xlim(-3, 3); ax.set_ylim(-3, 3); ax.set_aspect("equal")
    ax.set_xticks([-3, 0, 3]); ax.set_yticks([-3, 0, 3])
    ax.set_xlabel(r"$x_1$")
    ax.set_title(title, fontsize=9)
    ax.text(0.03, 0.97, f"off $R$: {n_off_changed}/{n_off} boxes changed", transform=ax.transAxes,
            va="top", ha="left", fontsize=7.2,
            bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="0.6", lw=0.4))


def main():
    b = np.load(f"{RES}/exp5_baselines.npz")
    e1 = np.load(f"{RES}/exp1_vanderpol_cert.npz")
    meta = json.load(open(f"{RES}/exp1_vanderpol.json"))
    R = (np.array(meta["R_lo"]), np.array(meta["R_hi"]))
    centers = b["centers"]; radius = np.asarray(b["radius"]); base = b["base_eps"]
    Rmask = b["Rmask"]

    d_ours = e1["eps_B_after"] - e1["eps_B_base"]
    d_glob = b["global"] - base
    d_last = b["lastlayer"] - base
    vmax = float(max(np.abs(d_ours).max(), np.abs(d_glob).max(), np.abs(d_last).max()))
    norm = TwoSlopeNorm(vcenter=0.0, vmin=-vmax, vmax=vmax)
    cmap = plt.cm.RdBu_r

    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.7))
    panel(axes[0], centers, radius, d_ours, Rmask, R, norm, cmap, "local refinement (ours)")
    panel(axes[1], centers, radius, d_glob, Rmask, R, norm, cmap, "global fine-tune")
    panel(axes[2], centers, radius, d_last, Rmask, R, norm, cmap, "last-layer fine-tune")
    axes[0].set_ylabel(r"$x_2$")
    fig.subplots_adjust(left=0.06, right=0.9, wspace=0.12, bottom=0.14, top=0.9)
    cax = fig.add_axes([0.92, 0.16, 0.017, 0.7])
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax)
    cb.set_label(r"$\Delta\varepsilon_B$  (tighter $\leftarrow$ 0 $\rightarrow$ looser)", fontsize=8)
    fig.savefig(f"{RES}/fig_exp5_regression.pdf", bbox_inches="tight")
    fig.savefig(f"{RES}/fig_exp5_regression.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote fig_exp5_regression.{{pdf,png}} | vmax={vmax:.3f} | "
          f"changed off-R: ours={int(np.sum((np.abs(d_ours)>1e-6) & ~Rmask))}, "
          f"global={int(np.sum((np.abs(d_glob)>1e-6) & ~Rmask))}, last={int(np.sum((np.abs(d_last)>1e-6) & ~Rmask))}",
          flush=True)


if __name__ == "__main__":
    main()
