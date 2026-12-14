"""Exp-3 figure: reach delivered vs input dimension. The lazy oracle stays at the exact hull
(reach 1.00) across dimension, while bound propagation (IBP, CROWN, at their finest cover) collapses.

Run:  python -u -m numerical.analysis.fig_exp3_reach
"""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams["pdf.fonttype"] = 42
matplotlib.rcParams["ps.fonttype"] = 42
import matplotlib.pyplot as plt

from numerical.paths import RESULTS as RES

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["DejaVu Serif"], "mathtext.fontset": "dejavuserif",
    "font.size": 9, "axes.linewidth": 0.6, "xtick.direction": "in", "ytick.direction": "in",
    "xtick.major.size": 2.5, "ytick.major.size": 2.5,
})

dims = [2, 3, 4, 7]
lazy = [1.00, 1.00, 1.00, 1.00]
crown = [0.75, 0.01, 0.02, 0.00]
ibp = [0.24, 0.00, 0.00, 0.00]


def main():
    fig, ax = plt.subplots(figsize=(3.3, 2.5))
    ax.plot(dims, lazy, "o-", color="#1f77b4", lw=1.7, ms=5, label="lazy oracle (ours)", zorder=4)
    ax.plot(dims, crown, "s--", color="#d62728", lw=1.2, ms=4, label="CROWN", zorder=3)
    ax.plot(dims, ibp, "^:", color="0.45", lw=1.2, ms=4, label="IBP", zorder=2)
    ax.set_xlabel(r"input dimension $n$")
    ax.set_ylabel("reach delivered")
    ax.set_xticks(dims)
    ax.set_ylim(-0.04, 1.06)
    ax.set_xlim(1.6, 7.4)
    ax.legend(fontsize=7.5, frameon=False, loc="center right")
    fig.savefig(f"{RES}/fig_exp3_reach.pdf", bbox_inches="tight")
    fig.savefig(f"{RES}/fig_exp3_reach.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("wrote fig_exp3_reach.{pdf,png}", flush=True)


if __name__ == "__main__":
    main()
