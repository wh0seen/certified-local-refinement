"""Exp-2 figure: certified eps_C staircase for the minimax drawdown on VanDerPol.

Reads exp2_final.json (certified staircase) and, if present, exp2_floormap.json for the certified
floor max_B phi(B). Shows the global certified bound eps_C falling as Algorithm 1 refines the worst box
(the reducible corners), the floor as a loose lower bound, and the run terminating at the first
inexpressible box (the expressibility plateau). Exports PDF + PNG; the caption goes in LaTeX.

Run:  python -u -m numerical.analysis.fig_exp2_staircase
"""
from __future__ import annotations

import json
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams["pdf.fonttype"] = 42
matplotlib.rcParams["ps.fonttype"] = 42
import matplotlib.pyplot as plt

from numerical.paths import RESULTS as RES
HALT_BOX = [-2.5, -0.5]

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["DejaVu Serif"], "mathtext.fontset": "dejavuserif",
    "font.size": 9, "axes.linewidth": 0.6, "xtick.direction": "in", "ytick.direction": "in",
    "xtick.major.size": 2.5, "ytick.major.size": 2.5,
})


def main():
    d = json.load(open(f"{RES}/exp2_final.json"))
    stair = list(d["stair"])
    results = {r["i"]: r for r in d["results"]}
    order = d["order"]
    term_eps = d["term_eps"]


    floor = d.get("curv_floor", 0.0)
    if os.path.exists(f"{RES}/exp2_floormap.json"):
        floor = json.load(open(f"{RES}/exp2_floormap.json")).get("max_phi", floor)

    n = len(stair)
    steps = list(range(n)) + [n]
    ys = stair + [stair[-1]]

    fig, ax = plt.subplots(figsize=(3.5, 2.7))
    ax.step(steps, ys, where="post", color="#1f77b4", lw=1.5, zorder=3)
    ax.plot(range(n), stair, "o", color="#1f77b4", ms=4.5, zorder=4)


    cB = None
    if os.path.exists(f"{RES}/b1_capacity.json"):
        rows = json.load(open(f"{RES}/b1_capacity.json"))
        hit = [r for r in rows if r["box"] == HALT_BOX]
        if hit:
            cB = hit[0]["unconstrained_cB"]


    if cB is not None:
        ax.axhspan(cB, stair[-1], color="#d62728", alpha=0.09, zorder=0)
        ax.axhspan(floor, cB, color="0.5", alpha=0.07, zorder=0)
        ax.axhline(cB, ls=(0, (3, 2)), color="#d62728", lw=1.0, zorder=1)
        ax.text(0.05, cB, r" free adapter $c(B^\star)$", va="bottom", ha="left",
                fontsize=7, color="#d62728")
    else:
        ax.axhspan(floor, stair[-1], color="#d62728", alpha=0.07, zorder=0)
    ax.axhline(floor, ls=(0, (4, 2)), color="0.4", lw=1.0, zorder=1)
    ax.text(n, floor, r" $\max_B\varphi(B)$", va="bottom", ha="right", fontsize=7.5, color="0.35")


    ax.annotate("halt: locality binds,\nnot capacity", xy=(n, stair[-1]), xytext=(-4, 20),
                textcoords="offset points", ha="right", fontsize=7, color="#d62728",
                arrowprops=dict(arrowstyle="->", color="#d62728", lw=0.7))

    ax.set_xlabel("worst boxes corrected")
    ax.set_ylabel(r"certified $\varepsilon_{\mathcal{C}}$")
    ax.set_xlim(-0.3, n + 0.3)
    ax.set_ylim(0, stair[0] * 1.06)
    ax.set_xticks(range(n + 1))

    fig.savefig(f"{RES}/fig_exp2_staircase.pdf", bbox_inches="tight")
    fig.savefig(f"{RES}/fig_exp2_staircase.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"staircase {['%.3f' % s for s in stair]} -> terminate; floor={floor:.3f}; "
          f"probe c(B*)={cB if cB is None else round(cB,3)}", flush=True)
    print("wrote fig_exp2_staircase.{pdf,png}", flush=True)


if __name__ == "__main__":
    main()
