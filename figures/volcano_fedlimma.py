"""
volcano_fedlimma.py
====================
Side-by-side volcano plot: R-limma (baseline) vs Fed-limma (Flower, novel tool).

Matches the visual style of the user's existing R-DESeq2 vs PyDESeq2 plots:
  - Two-panel layout, shared x/y limits
  - Title with dataset name + sample count
  - "Default parameters |LFC| ≥ 2.0, padj < 0.05" subtitle
  - Bold "Down: X" (blue, top-left) / "Up: Y" (red, top-right) counters
  - Top-N gene labels on the most significant DEGs

Usage:
    python volcano_fedlimma.py \
        --baseline  results/bottomly_baseline.csv \
        --federated results/bottomly_flower.csv \
        --dataset   "Bottomly" \
        --samples   21 \
        --out       figures/volcano_bottomly_fedlimma.png

Optional:
    --logfc-thresh 2.0         (default 2.0)
    --padj-thresh  0.05        (default 0.05)
    --label-top    3           (top-N gene labels per side; 0 = no labels)
    --max-label-degs 100       (skip labeling if a panel has > this many DEGs)
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib as mpl

# ----- matplotlib defaults ---------------------------------------------------
mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.labelsize": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "figure.dpi": 100,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})

# Colors matching the user's existing plots
C_UP   = "#C0392B"   # red — upregulated
C_DOWN = "#3D7AB8"   # blue — downregulated
C_NS   = "#C8C8C8"   # light grey — not significant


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
        elif cl in ("gene", "gene_id", "ensembl_id", "symbol"):
            rename[c] = "gene"
    df = df.rename(columns=rename)
    if "gene" not in df.columns:
        df = df.rename(columns={df.columns[0]: "gene"})
    return df[["gene", "logFC", "P.Value", "adj.P.Val"]].dropna()


def safe_log10p(p):
    p = np.asarray(p, dtype=float)
    p = np.clip(p, 1e-300, 1.0)
    return -np.log10(p)


def classify(df, lfc_t, padj_t):
    sig  = df["adj.P.Val"].values < padj_t
    up   = sig & (df["logFC"].values >  lfc_t)
    down = sig & (df["logFC"].values < -lfc_t)
    cols = np.full(len(df), C_NS, dtype=object)
    cols[up]   = C_UP
    cols[down] = C_DOWN
    return cols, up, down


def label_top_genes(ax, df, mask, side, top_n, x_range):
    """Label the most significant DEGs. side: 'up' or 'down'.
    Labels are placed at the gene's exact (x, y) position with horizontal offset.
    """
    if top_n == 0 or mask.sum() == 0:
        return
    sub = df.loc[mask].copy()
    sub["mlog10p"] = safe_log10p(sub["adj.P.Val"].values)
    sub = sub.nlargest(top_n, "mlog10p")

    offset = 0.025 * (x_range[1] - x_range[0])
    for _, row in sub.iterrows():
        x = row["logFC"]
        y = safe_log10p(np.array([row["adj.P.Val"]]))[0]
        if side == "up":
            ax.annotate(str(row["gene"]),
                        xy=(x, y), xytext=(x + offset, y),
                        ha="left", va="center",
                        fontsize=7.5, color="black", alpha=0.9,
                        annotation_clip=False)
        else:
            ax.annotate(str(row["gene"]),
                        xy=(x, y), xytext=(x - offset, y),
                        ha="right", va="center",
                        fontsize=7.5, color="black", alpha=0.9,
                        annotation_clip=False)


def panel(ax, df, panel_title, lfc_t, padj_t, xlim, ylim,
          label_top, max_label_degs, show_ylabel):
    x = df["logFC"].values
    y = safe_log10p(df["adj.P.Val"].values)
    cols, up_mask, down_mask = classify(df, lfc_t, padj_t)

    # Plot NS first, DE on top
    ns_mask = ~(up_mask | down_mask)
    ax.scatter(x[ns_mask], y[ns_mask], c=C_NS, s=6, alpha=0.35,
               edgecolors="none", rasterized=True)
    ax.scatter(x[up_mask],   y[up_mask],   c=C_UP,   s=10, alpha=0.85,
               edgecolors="none", rasterized=True)
    ax.scatter(x[down_mask], y[down_mask], c=C_DOWN, s=10, alpha=0.85,
               edgecolors="none", rasterized=True)

    # Thresholds
    ax.axhline(-np.log10(padj_t), color="grey", lw=0.7, ls="--", alpha=0.6)
    ax.axvline( lfc_t,            color="grey", lw=0.7, ls="--", alpha=0.6)
    ax.axvline(-lfc_t,            color="grey", lw=0.7, ls="--", alpha=0.6)

    ax.set_xlim(xlim)
    ax.set_ylim(ylim)
    ax.set_title(panel_title, fontsize=12, fontweight="bold", pad=8)
    ax.set_xlabel("log$_2$ Fold Change")
    if show_ylabel:
        ax.set_ylabel("$-$log$_{10}$ (adjusted p-value)")

    n_up, n_down = int(up_mask.sum()), int(down_mask.sum())
    # Big "Down: N" / "Up: N" — top-left / top-right
    ax.text(0.03, 0.96, f"Down: {n_down}", transform=ax.transAxes,
            ha="left", va="top",
            fontsize=12, color=C_DOWN, fontweight="bold")
    ax.text(0.97, 0.96, f"Up: {n_up}", transform=ax.transAxes,
            ha="right", va="top",
            fontsize=12, color=C_UP, fontweight="bold")

    # Top-N gene labels — only if not too cluttered
    if n_up <= max_label_degs:
        label_top_genes(ax, df, up_mask, "up", label_top, xlim)
    if n_down <= max_label_degs:
        label_top_genes(ax, df, down_mask, "down", label_top, xlim)


def shared_limits(dfs, padj_t, pad_x=0.4, pad_y_frac=0.08):
    xs = np.concatenate([d["logFC"].values for d in dfs])
    ys = np.concatenate([safe_log10p(d["adj.P.Val"].values) for d in dfs])
    xmax = np.nanpercentile(np.abs(xs), 99.7) + pad_x
    ymax = np.nanmax(ys) * (1 + pad_y_frac)
    return (-xmax, xmax), (0, ymax)


def make_figure(baseline_df, federated_df, dataset, samples,
                lfc_t, padj_t, label_top, max_label_degs, out_path):
    xlim, ylim = shared_limits([baseline_df, federated_df], padj_t)

    fig, axes = plt.subplots(1, 2, figsize=(13, 6),
                             sharex=False, sharey=False)

    panel(axes[0], baseline_df,  "R-limma (baseline)",   lfc_t, padj_t,
          xlim, ylim, label_top, max_label_degs, show_ylabel=True)
    panel(axes[1], federated_df, "Fed-limma (Flower)",   lfc_t, padj_t,
          xlim, ylim, label_top, max_label_degs, show_ylabel=False)

    fig.suptitle(
        f"R-limma vs Fed-limma  —  {dataset}  (n = {samples} samples)\n"
        f"Default parameters    |LFC| ≥ {lfc_t},    padj < {padj_t}",
        fontsize=13, fontweight="bold", y=1.02,
    )
    fig.tight_layout()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    fig.savefig(out_path.with_suffix(".pdf"))
    plt.close(fig)
    print(f"Saved: {out_path}")
    print(f"Saved: {out_path.with_suffix('.pdf')}")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--baseline",  required=True,
                   help="R-limma baseline result CSV")
    p.add_argument("--federated", required=True,
                   help="Fed-limma (Flower) result CSV")
    p.add_argument("--dataset",   required=True,
                   help='Dataset name shown in title (e.g. "Bottomly", "BRCA")')
    p.add_argument("--samples",   required=True, type=int,
                   help="Total sample count, shown in title")
    p.add_argument("--out",       required=True,
                   help="Output path (e.g. figures/volcano_bottomly.png)")
    p.add_argument("--logfc-thresh", type=float, default=2.0)
    p.add_argument("--padj-thresh",  type=float, default=0.05)
    p.add_argument("--label-top",    type=int,   default=3,
                   help="Top-N gene labels per side (0 = no labels)")
    p.add_argument("--max-label-degs", type=int, default=100,
                   help="Skip labels if a panel has more DEGs than this")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    baseline_df  = load(args.baseline)
    federated_df = load(args.federated)
    make_figure(baseline_df, federated_df,
                dataset=args.dataset, samples=args.samples,
                lfc_t=args.logfc_thresh, padj_t=args.padj_thresh,
                label_top=args.label_top, max_label_degs=args.max_label_degs,
                out_path=args.out)
