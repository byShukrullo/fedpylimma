"""
volcano_grid.py
================
Side-by-side volcano plot — 3 methods × 2 datasets grid for thesis.

    Columns: R baseline (centralized) | Stage 1 (direct) | Stage 2 (Flower)
    Rows:    Bottomly                  | BRCA

Per-row shared axis limits so the three methods are visually comparable
within each dataset. Wong 2011 colorblind-safe palette, matching
make_figures.py conventions.

Usage:
    python volcano_grid.py \
        --bottomly-baseline ... --bottomly-stage1 ... --bottomly-flower ... \
        --brca-baseline ...     --brca-stage1 ...     --brca-flower ... \
        --out figures/volcano_grid.png

Optional flags:
    --logfc-thresh 1.0      |logFC| cutoff for "DE" coloring (default 1.0)
    --padj-thresh  0.05     adj.P.Val cutoff (default 0.05)
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib as mpl

# ----- matplotlib defaults (match make_figures.py) ---------------------------
mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.labelsize": 9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "figure.dpi": 100,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})

# Wong 2011 colorblind-safe
C_UP   = "#D55E00"   # vermilion — upregulated
C_DOWN = "#0072B2"   # blue      — downregulated
C_NS   = "#bbbbbb"   # grey      — not significant


# ----- helpers ----------------------------------------------------------------
def load(path: str) -> pd.DataFrame:
    """Load a DEA result CSV and standardize column names."""
    df = pd.read_csv(path)
    rename = {}
    for c in df.columns:
        cl = c.lower()
        if cl in ("logfc", "log2foldchange", "log2fc"):
            rename[c] = "logFC"
        elif cl in ("p.value", "pvalue", "p_value"):
            rename[c] = "P.Value"
        elif cl in ("adj.p.val", "padj", "fdr"):
            rename[c] = "adj.P.Val"
        elif cl in ("gene", "gene_id", "ensembl_id"):
            rename[c] = "gene"
    df = df.rename(columns=rename)
    if "gene" not in df.columns:
        df = df.rename(columns={df.columns[0]: "gene"})
    return df[["gene", "logFC", "P.Value", "adj.P.Val"]].dropna()


def safe_log10p(p):
    p = np.asarray(p, dtype=float)
    p = np.clip(p, 1e-300, 1.0)
    return -np.log10(p)


def classify(df: pd.DataFrame, lfc_t: float, padj_t: float) -> np.ndarray:
    """Return array of colors per gene: up / down / NS."""
    sig = df["adj.P.Val"].values < padj_t
    up   = sig & (df["logFC"].values >  lfc_t)
    down = sig & (df["logFC"].values < -lfc_t)
    cols = np.full(len(df), C_NS, dtype=object)
    cols[up]   = C_UP
    cols[down] = C_DOWN
    return cols, up.sum(), down.sum()


def panel(ax, df, title, lfc_t, padj_t, xlim, ylim, show_ylabel, show_xlabel):
    """Draw one volcano panel."""
    x = df["logFC"].values
    y = safe_log10p(df["P.Value"].values)
    cols, n_up, n_down = classify(df, lfc_t, padj_t)

    # Plot NS first (background), then DE on top
    ns_mask = cols == C_NS
    ax.scatter(x[ns_mask], y[ns_mask], c=C_NS, s=4, alpha=0.4,
               edgecolors="none", rasterized=True)
    ax.scatter(x[~ns_mask], y[~ns_mask], c=cols[~ns_mask], s=5, alpha=0.75,
               edgecolors="none", rasterized=True)

    # Threshold guides
    ax.axhline(-np.log10(padj_t), color="black", lw=0.5, ls="--", alpha=0.4)
    ax.axvline( lfc_t,            color="black", lw=0.5, ls="--", alpha=0.4)
    ax.axvline(-lfc_t,            color="black", lw=0.5, ls="--", alpha=0.4)

    ax.set_xlim(xlim)
    ax.set_ylim(ylim)
    ax.set_title(title, fontsize=10, pad=4)

    if show_xlabel:
        ax.set_xlabel("log$_2$ fold change")
    if show_ylabel:
        ax.set_ylabel("$-$log$_{10}$ p-value")

    # DEG counts (top-left for down, top-right for up)
    ax.text(0.02, 0.97, f"↓ {n_down:,}", transform=ax.transAxes,
            ha="left", va="top", fontsize=8, color=C_DOWN, fontweight="bold")
    ax.text(0.98, 0.97, f"↑ {n_up:,}", transform=ax.transAxes,
            ha="right", va="top", fontsize=8, color=C_UP, fontweight="bold")

    ax.grid(True, alpha=0.15, lw=0.5)


def shared_limits(dfs, padj_t, pad_x=0.5, pad_y=0.5):
    """Compute shared (xlim, ylim) across a list of result DataFrames."""
    xs = np.concatenate([d["logFC"].values for d in dfs])
    ys = np.concatenate([safe_log10p(d["P.Value"].values) for d in dfs])
    # Symmetric x range
    xmax = np.nanpercentile(np.abs(xs), 99.5) + pad_x
    ymax = np.nanpercentile(ys, 99.5) + pad_y
    return (-xmax, xmax), (0, ymax)


# ----- main ------------------------------------------------------------------
def make_grid(datasets, lfc_t, padj_t, out_path):
    """
    datasets: dict like
        {"Bottomly": {"Baseline": df, "Stage 1": df, "Stage 2 (Flower)": df},
         "BRCA":     {...}}
    """
    n_rows = len(datasets)
    n_cols = 3
    fig, axes = plt.subplots(n_rows, n_cols,
                             figsize=(9.5, 3.2 * n_rows),
                             sharex=False, sharey=False)
    if n_rows == 1:
        axes = axes[np.newaxis, :]

    for r, (ds_name, methods) in enumerate(datasets.items()):
        # Per-row shared limits so methods are directly comparable
        xlim, ylim = shared_limits(list(methods.values()), padj_t)
        for c, (m_name, df) in enumerate(methods.items()):
            ax = axes[r, c]
            title = m_name if r == 0 else ""  # column headers on first row
            panel(ax, df, title, lfc_t, padj_t,
                  xlim=xlim, ylim=ylim,
                  show_ylabel=(c == 0),
                  show_xlabel=(r == n_rows - 1))

        # Row label on the left
        axes[r, 0].text(-0.22, 0.5, ds_name, transform=axes[r, 0].transAxes,
                        ha="center", va="center", rotation=90,
                        fontsize=11, fontweight="bold")

    # Legend
    handles = [
        plt.Line2D([0], [0], marker="o", linestyle="", color=C_UP,
                   markersize=6, label=f"Up  (adj.p<{padj_t}, logFC>{lfc_t})"),
        plt.Line2D([0], [0], marker="o", linestyle="", color=C_DOWN,
                   markersize=6, label=f"Down (adj.p<{padj_t}, logFC<-{lfc_t})"),
        plt.Line2D([0], [0], marker="o", linestyle="", color=C_NS,
                   markersize=6, label="Not significant"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=3,
               bbox_to_anchor=(0.5, -0.02), frameon=False)

    fig.suptitle("Side-by-side volcano comparison — methods × datasets",
                 fontsize=11, fontweight="bold", y=1.0)
    fig.tight_layout(rect=[0.03, 0.03, 1.0, 0.98])
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    fig.savefig(out_path.with_suffix(".pdf"))
    plt.close(fig)
    print(f"Saved: {out_path}")
    print(f"Saved: {out_path.with_suffix('.pdf')}")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--bottomly-baseline", required=True)
    p.add_argument("--bottomly-stage1",   required=True)
    p.add_argument("--bottomly-flower",   required=True)
    p.add_argument("--brca-baseline",     required=True)
    p.add_argument("--brca-stage1",       required=True)
    p.add_argument("--brca-flower",       required=True)
    p.add_argument("--out",        default="figures/volcano_grid.png")
    p.add_argument("--logfc-thresh", type=float, default=1.0)
    p.add_argument("--padj-thresh",  type=float, default=0.05)
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    datasets = {
        "Bottomly": {
            "R baseline":        load(args.bottomly_baseline),
            "Stage 1 (direct)":  load(args.bottomly_stage1),
            "Stage 2 (Flower)":  load(args.bottomly_flower),
        },
        "BRCA": {
            "R baseline":        load(args.brca_baseline),
            "Stage 1 (direct)":  load(args.brca_stage1),
            "Stage 2 (Flower)":  load(args.brca_flower),
        },
    }
    make_grid(datasets, args.logfc_thresh, args.padj_thresh, args.out)
