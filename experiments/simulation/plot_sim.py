#!/usr/bin/env python3
"""Figures of the simulation: python plot_sim.py sim_out  (reads summary.csv)"""
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

out = sys.argv[1]
s = pd.read_csv(f"{out}/summary.csv")
INK, MUTED, GRID = "#1a1a1a", "#6b6b6b", "#e6e6e3"
# method: (label, color, marker, filled)
METHODS = {
    "federated ~group+site": ("Federated = pooled, group + site", "#257de0", "o", True),
    "federated ~group": ("Federated = pooled, group only", MUTED, "o", False),
    "meta_fixed": ("Meta-analysis, fixed effect", "#f47230", "s", True),
    "meta_random": ("Meta-analysis, random effects", "#00b894", "^", True),
    "stouffer_n": ("Meta-analysis, Stouffer", "#f2a600", "D", True),
}
COMPS = {"balanced": "Balanced", "size": "Unequal sizes",
         "strong": "Unequal group ratios", "onegroup": "One site, one group"}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.edgecolor": MUTED,
                     "text.color": INK, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED})

for effect, name in ((True, "fig_site_effect"), (False, "fig_no_site_effect")):
    fig, axes = plt.subplots(2, 4, figsize=(8.4, 5.0), sharex=True, sharey="row")
    for col, (comp, title) in enumerate(COMPS.items()):
        d = s[(s.composition == comp) & (s.site_effect == effect)]
        for row, (y, sd) in enumerate((("fdr", "fdr_mcse"), ("power", "power_mcse"))):
            ax = axes[row, col]
            for i, (m, (lab, c, mk, filled)) in enumerate(METHODS.items()):
                v = d[d.method == m].sort_values("n_per_group")
                x = np.arange(3) + (i - 2) * 0.15
                ax.errorbar(x, v[y], yerr=1.96 * v[sd], fmt=mk, ms=5, color=c, lw=1,
                            mfc=c if filled else "white", label=lab, zorder=3)
            ax.grid(axis="y", color=GRID, lw=0.7)
            ax.set_axisbelow(True)
            ax.spines[["top", "right"]].set_visible(False)
            for b in (0.5, 1.5):
                ax.axvline(b, color=GRID, lw=0.7)
            ax.set_xlim(-0.5, 2.5)
            ax.tick_params(length=0)
        ax = axes[0, col]
        ax.set_title(title, fontsize=9)
        ax.axhline(0.05, color=INK, lw=0.9, ls="--", zorder=2)
        ax.set_yscale("log")
        ax.set_ylim(0.004, 1)
        ax.set_yticks([0.01, 0.05, 0.1, 0.5, 1], ["0.01", "0.05", "0.1", "0.5", "1"])
        ax.minorticks_off()
        axes[1, col].set_ylim(0, 1)
        axes[1, col].set_xticks(range(3), ["6", "20", "100"])
    axes[0, 0].set_ylabel("Observed FDR (log scale)")
    axes[1, 0].set_ylabel("Power")
    fig.supxlabel("Samples per group, all sites together", fontsize=8, y=0.09)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="lower center", ncol=3,
               frameon=False, fontsize=8)
    fig.tight_layout(rect=(0, 0.10, 1, 1))
    fig.savefig(f"{out}/{name}.png", dpi=300)
    fig.savefig(f"{out}/{name}.pdf")
