#!/usr/bin/env python3
"""
Figures 3, 4, 5, S1 and S2 of the manuscript, plus the Bottomly versions of
Figures 3 and 5, from the read-count results.

Usage: python 06_make_figures.py RESULTS_DIR FIGURE_DIR
"""
import io
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

RESULTS, OUT = Path(sys.argv[1]), Path(sys.argv[2])
OUT.mkdir(parents=True, exist_ok=True)
BLUE, RED, GRAY = "#1f77b4", "#c0392b", "#b5b5b5"
EPS = np.finfo(float).eps
FC = r"$\log_2$FC"

plt.rcParams.update({
    "font.family": "serif", "font.size": 9, "axes.titlesize": 10, "axes.titleweight": "bold",
    "axes.titlelocation": "left", "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False, "legend.fontsize": 8.5})


def load(run, name):
    return pd.read_csv(RESULTS / run / f"{name}.csv", index_col=0, float_precision="round_trip")


def save(fig, name):
    # TIFF without an alpha channel, 300 dpi at print size
    buffer = io.BytesIO()
    fig.savefig(buffer, dpi=300, bbox_inches="tight")
    Image.open(buffer).convert("RGB").save(OUT / f"{name}.tif", dpi=(300, 300),
                                           compression="tiff_lzw")
    fig.savefig(OUT / f"{name}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def sci(x):
    mantissa, exponent = f"{x:.1e}".split("e")
    return rf"${mantissa} \times 10^{{{int(exponent)}}}$"


def strong(t):
    return (t["adj.P.Val"] < 0.05) & (t["logFC"].abs() >= 1)


def difference_histogram(ax, a, b, title):
    d = (a["logFC"] - b.loc[a.index, "logFC"]).abs().to_numpy()
    logs = np.log10(d[d > 0])
    ax.hist(logs, bins=np.arange(-16.2, -12.3, 0.08), color=BLUE, edgecolor="white", linewidth=0.4)
    ax.axvline(np.log10(EPS), ls="--", c=RED, lw=1.2)
    assert logs.max() < -12.4
    print(f"{title}: {(logs < -16.2).sum()} genes left of the axis")
    ax.set_xlim(-16.2, -12.4)
    ax.set_ylim(0, ax.get_ylim()[1] * 1.28)
    ax.text(np.log10(EPS), 0.99, r" float64 $\varepsilon$", transform=ax.get_xaxis_transform(),
            va="top", fontsize=8.5)
    ax.text(0.99, 0.99, f"max $|\\Delta|$ = {sci(d.max())}\n{(d == 0).sum():,} of {len(d):,} equal",
            transform=ax.transAxes, va="top", ha="right", fontsize=8.5)
    ax.set_xlabel(rf"$\log_{{10}}\,|\Delta${FC}$|$")
    ax.set_ylabel("Number of genes")
    ax.set_title(title)


def identity_scatter(ax, x, y, xlabel, ylabel, title, note, color=BLUE):
    ax.scatter(x, y, s=2, c=color, alpha=0.35, linewidths=0, rasterized=True)
    lim = [min(x.min(), y.min()), max(x.max(), y.max())]
    ax.plot(lim, lim, ls="--", c="0.35", lw=0.8)
    ax.set(xlim=lim, ylim=lim, xlabel=xlabel, ylabel=ylabel, title=title)
    ax.text(0.04, 0.97, note, transform=ax.transAxes, va="top", fontsize=8.5)


def volcano(ax, t, title, xmax, ymax):
    y = -np.log10(t["adj.P.Val"].clip(lower=1e-300))
    sig = strong(t)
    up, down = sig & (t["logFC"] > 0), sig & (t["logFC"] < 0)
    for mask, color in ((~sig, GRAY), (up, RED), (down, BLUE)):
        ax.scatter(t["logFC"][mask], y[mask], s=2.5, c=color, alpha=0.5, linewidths=0,
                   rasterized=True)
    ax.axhline(-np.log10(0.05), ls="--", lw=0.7, c="k")
    for x in (-1, 1):
        ax.axvline(x, ls="--", lw=0.7, c="k")
    ax.set(xlim=(-xmax, xmax), ylim=(0, ymax * 1.14), title=title,
           xlabel=r"$\log_2$ fold change", ylabel=r"$-\log_{10}$ adjusted $p$")
    ax.text(0.02, 0.99, f"{down.sum():,} down", transform=ax.transAxes, va="top", fontsize=8.5)
    ax.text(0.98, 0.99, f"{up.sum():,} up", transform=ax.transAxes, va="top", ha="right",
            fontsize=8.5)


def volcano_limits(*tables):
    x = max(t["logFC"].abs().max() for t in tables) * 1.03
    y = max((-np.log10(t["adj.P.Val"].clip(lower=1e-300))).max() for t in tables)
    return x, y


def exactness_figure(run, name):
    pooled, fed = load(run, "pooled"), load(run, "federated_3sites")
    fig, ax = plt.subplots(2, 2, figsize=(7.2, 6.4))
    difference_histogram(ax[0, 0], pooled, fed, "(a) Difference per gene")
    r = np.corrcoef(pooled["logFC"], fed["logFC"])[0, 1]
    identity_scatter(ax[0, 1], pooled["logFC"], fed["logFC"], f"{FC}, pooled",
                     f"{FC}, federated", "(b) Fold changes", f"$r$ = {r:.10f}")
    lim = volcano_limits(pooled, fed)
    volcano(ax[1, 0], pooled, "(c) Pooled, one client", *lim)
    volcano(ax[1, 1], fed, "(d) Federated, three clients", *lim)
    assert (strong(pooled) == strong(fed)).all()
    fig.tight_layout(h_pad=1.8, w_pad=1.8)
    save(fig, name)


def batch_figure(name):
    s = pd.read_csv(RESULTS / "summary_batch_seeds.csv")
    s = s[s["run"] == "brca_readcounts"].set_index(["design", "composition"])
    comps = ["balanced", "mild", "strong"]
    fig, ax = plt.subplots(1, 3, figsize=(7.6, 2.7))
    for a, col, title, label in (
            (ax[0], "precision", "(a) Precision", "Fraction of selected genes\nin the reference set"),
            (ax[1], "recall", "(b) Recall", "Fraction of the reference\nset that is selected"),
            (ax[2], "rmse", "(c) Fold-change error", f"RMSE of {FC}")):
        for design, legend, color, marker, dx in (
                ("group", r"$\sim$ group", RED, "o", -0.06),
                ("group+site", r"$\sim$ group + site", BLUE, "s", 0.06)):
            d = s.loc[design].loc[comps]
            mid = d[f"{col}_median"]
            a.errorbar(np.arange(3) + dx, mid,
                       yerr=[mid - d[f"{col}_min"], d[f"{col}_max"] - mid],
                       color=color, marker=marker, ms=6, lw=1.8, elinewidth=1.2, capsize=3,
                       label=legend)
        a.set_xticks(range(3), ["Balanced", "Mild", "Strong"])
        a.set(title=title, ylabel=label, xlim=(-0.35, 2.35))
        a.grid(axis="y", alpha=0.25, lw=0.5)
    ax[0].set_ylim(0.85, 1.005)
    ax[1].set_ylim(0.85, 1.005)
    ax[2].set_ylim(0, None)
    fig.tight_layout(w_pad=1.4, rect=(0, 0, 1, 0.92))
    fig.legend(*ax[0].get_legend_handles_labels(), loc="upper center", ncol=2)
    save(fig, name)


def agreement_figure(run, name):
    py = load(run, "pooled")
    r_default, r_fixed = (load(run, n).loc[py.index] for n in ("R_limma", "R_limma_span05"))
    x, y = r_default["logFC"], py["logFC"]
    px, py_ = (-np.log10(t["P.Value"].clip(lower=1e-300)) for t in (r_default, py))
    fig, ax = plt.subplots(2, 3, figsize=(9.8, 6.2))
    identity_scatter(ax[0, 0], x, y, f"{FC}, R", f"{FC}, this work", "(a) Fold changes",
                     f"$r$ = {np.corrcoef(x, y)[0, 1]:.6f}\n$n$ = {len(x):,}")
    identity_scatter(ax[0, 1], px, py_, r"$-\log_{10} p$, R", r"$-\log_{10} p$, this work",
                     "(b) Significance", f"$\\rho$ = {px.corr(py_, method='spearman'):.6f}")
    diff = y - x
    bias, loa = diff.mean(), 1.96 * diff.std()
    a = ax[0, 2]
    a.scatter((x + y) / 2, diff, s=2, c=BLUE, alpha=0.35, linewidths=0, rasterized=True)
    a.axhline(bias, c=RED, lw=1.1)
    for v in (bias - loa, bias + loa):
        a.axhline(v, c=RED, lw=0.9, ls="--")
    a.set(xlabel=f"Mean {FC}", ylabel=f"{FC}, this work $-$ R", title="(c) Bland-Altman")
    a.set_ylim(a.get_ylim()[0], a.get_ylim()[1] * 1.45)
    a.text(0.03, 0.98, f"bias = {sci(bias)}\nLoA = bias $\\pm$ {sci(loa)}",
           transform=a.transAxes, va="top", fontsize=8.5)
    lim = volcano_limits(r_default, py)
    volcano(ax[1, 0], r_default, "(d) R limma-voom", *lim)
    volcano(ax[1, 1], py, "(e) This work", *lim)
    a = ax[1, 2]
    ks = [10, 25, 50, 100, 200, 500, 1000, 2000, 5000]
    ours = py["P.Value"].sort_values(kind="stable").index
    for table, label, color, marker in ((r_fixed, "span 0.5 in both", BLUE, "s"),
                                        (r_default, "default span in R", RED, "o")):
        theirs = table["P.Value"].sort_values(kind="stable").index
        a.plot(ks, [len(set(ours[:k]) & set(theirs[:k])) / k for k in ks], color=color,
               marker=marker, ms=5, lw=1.8, label=label)
    a.set_xscale("log")
    a.set(xlabel="Top $K$ genes by $p$-value", ylabel="Overlap with R", ylim=(0.75, 1.01),
          title="(f) Top-$K$ overlap")
    a.grid(alpha=0.25, lw=0.5)
    a.legend(loc="lower right")
    fig.tight_layout(h_pad=1.8, w_pad=1.6)
    save(fig, name)


def framework_figure(name):
    ref = load("brca_readcounts", "federated_3sites")
    fig, ax = plt.subplots(2, 2, figsize=(7.2, 6.2))
    for col, (key, label) in enumerate((("flower", "Flower"), ("fedlang", "fedlang-py"))):
        t = load("brca_readcounts", key).loc[ref.index]
        assert ((t["adj.P.Val"] < 0.05) == (ref["adj.P.Val"] < 0.05)).all()
        difference_histogram(ax[0, col], ref, t, f"({'ab'[col]}) {label} and standalone")
        r = np.corrcoef(ref["logFC"], t["logFC"])[0, 1]
        identity_scatter(ax[1, col], ref["logFC"], t["logFC"], f"{FC}, standalone",
                         f"{FC}, {label}", f"({'cd'[col]}) Fold changes, {label}",
                         f"$r$ = {r:.10f}")
    fig.tight_layout(h_pad=1.8, w_pad=1.8)
    save(fig, name)


def multigroup_figure(name):
    summary = pd.read_csv(RESULTS / "summary_multigroup.csv")
    fig, axes = plt.subplots(2, 3, figsize=(9.8, 6.4))
    for ax, letter, row in zip(axes.flat, "abcdef", summary.itertuples()):
        run = f"{row.dataset}_{row.reference}_vs_{row.treatment}"
        fed = load("multigroup", f"{run}_federated")
        r = load("multigroup", f"{run}_R").loc[fed.index]
        title = f"{row.reference} vs {row.treatment}".replace(".", " ").replace("Virgin", "virgin")
        identity_scatter(ax, r["logFC"], fed["logFC"], f"{FC}, R", f"{FC}, federated",
                         f"({letter}) {title.replace('Lactating', 'lactating')}",
                         f"$r$ = {row.pearson_logFC:.6f}\n$F_1$ = {row.F1:.4f}\n$n$ = {row.genes:,}")
    fig.tight_layout(h_pad=1.8, w_pad=1.6)
    save(fig, name)


exactness_figure("brca_readcounts", "Figure3")
batch_figure("Figure4")
agreement_figure("brca_readcounts", "Figure5")
multigroup_figure("FigureS1")
framework_figure("FigureS2")
exactness_figure("bottomly_readcounts", "Bottomly_exactness")
agreement_figure("bottomly_readcounts", "Bottomly_agreement")
