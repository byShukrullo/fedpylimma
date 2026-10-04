"""
make_figures.py
================
Publication-quality figures for the fedlimma thesis.

Generates 6 figures from the centralized R baseline + Stage 1 (direct)
+ Stage 2 (Flower) result CSVs:

    fig1_scatter.png       — Flower vs R baseline scatter (logFC, -log10 p)
    fig2_volcano.png       — Volcano plot of Flower DEGs
    fig3_venn.png          — DEG overlap Venn (R baseline / Stage 1 / Stage 2)
    fig4_ma.png            — MA plot of Flower DEGs
    fig5_pvalue_hist.png   — P-value distribution comparison
    fig6_concordance.png   — Side-by-side Bottomly + BRCA metrics

Usage:
    python make_figures.py \
        --bottomly-baseline ... \
        --bottomly-stage1 ... \
        --bottomly-flower ... \
        --brca-baseline ... \
        --brca-stage1 ... \
        --brca-flower ... \
        --out-dir figures/
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib as mpl

# Publication-quality defaults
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

# Colors — colorblind-safe (Wong 2011)
C_BASELINE = "#0072B2"   # blue
C_STAGE1   = "#009E73"   # green
C_FLOWER   = "#D55E00"   # vermilion
C_UP       = "#D55E00"   # red-ish
C_DOWN     = "#0072B2"   # blue-ish
C_NS       = "#bbbbbb"   # grey
C_GRID     = "#eeeeee"


# ---------------------------------------------------------- 
def load(path: str) -> pd.DataFrame:
    """Load and standardize a result CSV."""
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
        elif cl in ("aveexpr", "avgexpr", "basemean"):
            rename[c] = "AveExpr"
    df = df.rename(columns=rename)
    if "gene" not in df.columns:
        df = df.rename(columns={df.columns[0]: "gene"})
    keep = ["gene", "logFC", "P.Value", "adj.P.Val"]
    if "AveExpr" in df.columns:
        keep.append("AveExpr")
    return df[[c for c in keep if c in df.columns]]


def safe_log10p(p):
    """-log10(p) with a floor to avoid -log10(0) = inf."""
    p = np.asarray(p, dtype=float)
    p_clip = np.clip(p, 1e-300, 1.0)
    return -np.log10(p_clip)


# ---------------------------------------------------------- 
# FIG 1: scatter — Flower vs R baseline
# ---------------------------------------------------------- 
def fig1_scatter(base, fed, dataset_name, out_path,
                 title_prefix="Federated vs R limma + UQ"):
    m = base.merge(fed, on="gene", suffixes=("_base", "_fed"))
    valid = m[["logFC_base", "logFC_fed"]].notna().all(axis=1)
    m = m[valid]

    fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.6))

    # ---- log2FC ----
    ax = axes[0]
    lo = min(m["logFC_base"].min(), m["logFC_fed"].min())
    hi = max(m["logFC_base"].max(), m["logFC_fed"].max())
    pad = 0.05 * (hi - lo)
    lim = (lo - pad, hi + pad)
    ax.scatter(m["logFC_base"], m["logFC_fed"],
                s=2, alpha=0.25, color=C_FLOWER, rasterized=True)
    ax.plot(lim, lim, "k--", linewidth=0.8, alpha=0.7)
    ax.set_xlim(lim); ax.set_ylim(lim)
    ax.set_xlabel("log$_2$FC (R baseline)")
    ax.set_ylabel("log$_2$FC (Flower)")
    r = np.corrcoef(m["logFC_base"], m["logFC_fed"])[0, 1]
    ax.text(0.05, 0.95, f"Pearson $r$ = {r:.4f}\n$n$ = {len(m):,}",
            transform=ax.transAxes, va="top",
            bbox=dict(boxstyle="round,pad=0.4", facecolor="white",
                      edgecolor="#cccccc", alpha=0.9))
    ax.set_title("(a) log$_2$ fold-change concordance", loc="left", fontweight="bold")
    ax.grid(True, color=C_GRID, linewidth=0.5)
    ax.set_axisbelow(True)

    # ---- -log10(P) ----
    ax = axes[1]
    lp_b = safe_log10p(m["P.Value_base"])
    lp_f = safe_log10p(m["P.Value_fed"])
    lo = 0
    hi = max(lp_b.max(), lp_f.max()) * 1.05
    ax.scatter(lp_b, lp_f, s=2, alpha=0.25, color=C_FLOWER, rasterized=True)
    ax.plot([lo, hi], [lo, hi], "k--", linewidth=0.8, alpha=0.7)
    ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
    ax.set_xlabel("$-\\log_{10}P$ (R baseline)")
    ax.set_ylabel("$-\\log_{10}P$ (Flower)")
    rho = pd.DataFrame({"a": lp_b, "b": lp_f}).corr(method="spearman").iloc[0, 1]
    ax.text(0.05, 0.95, f"Spearman $\\rho$ = {rho:.4f}",
            transform=ax.transAxes, va="top",
            bbox=dict(boxstyle="round,pad=0.4", facecolor="white",
                      edgecolor="#cccccc", alpha=0.9))
    ax.set_title("(b) Significance ranking concordance",
                  loc="left", fontweight="bold")
    ax.grid(True, color=C_GRID, linewidth=0.5)
    ax.set_axisbelow(True)

    fig.suptitle(f"{title_prefix} — {dataset_name}",
                  fontsize=11, fontweight="bold", y=1.02)
    fig.savefig(out_path)
    plt.close(fig)
    print(f"  saved {out_path}")


# ---------------------------------------------------------- 
# FIG 2: volcano plot
# ---------------------------------------------------------- 
def fig2_volcano(fed, dataset_name, out_path,
                 lfc_thresh=1.0, p_thresh=0.05):
    df = fed.copy()
    df["neglog10p"] = safe_log10p(df["adj.P.Val"])
    is_up = (df["logFC"] >= lfc_thresh) & (df["adj.P.Val"] < p_thresh)
    is_dn = (df["logFC"] <= -lfc_thresh) & (df["adj.P.Val"] < p_thresh)
    is_ns = ~(is_up | is_dn)

    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    ax.scatter(df.loc[is_ns, "logFC"], df.loc[is_ns, "neglog10p"],
                s=2, alpha=0.25, color=C_NS, rasterized=True, label=f"NS ({is_ns.sum():,})")
    ax.scatter(df.loc[is_up, "logFC"], df.loc[is_up, "neglog10p"],
                s=4, alpha=0.6, color=C_UP, rasterized=True, label=f"Up ({is_up.sum():,})")
    ax.scatter(df.loc[is_dn, "logFC"], df.loc[is_dn, "neglog10p"],
                s=4, alpha=0.6, color=C_DOWN, rasterized=True, label=f"Down ({is_dn.sum():,})")

    ax.axhline(-np.log10(p_thresh), color="k", linestyle="--", linewidth=0.6, alpha=0.5)
    ax.axvline(lfc_thresh, color="k", linestyle="--", linewidth=0.6, alpha=0.5)
    ax.axvline(-lfc_thresh, color="k", linestyle="--", linewidth=0.6, alpha=0.5)

    ax.set_xlabel("log$_2$ fold-change")
    ax.set_ylabel("$-\\log_{10}$ adj. $P$-value")
    ax.set_title(f"Volcano plot — Flower / {dataset_name}",
                 fontweight="bold", loc="left")
    ax.legend(loc="upper left", framealpha=0.9, edgecolor="#cccccc")
    ax.grid(True, color=C_GRID, linewidth=0.5)
    ax.set_axisbelow(True)

    fig.savefig(out_path)
    plt.close(fig)
    print(f"  saved {out_path}")


# ---------------------------------------------------------- 
# FIG 3: Venn diagram of DEGs
# ---------------------------------------------------------- 
def fig3_venn(base, stage1, fed, dataset_name, out_path, p_cut=0.05):
    base_set = set(base.loc[base["adj.P.Val"] < p_cut, "gene"])
    s1_set   = set(stage1.loc[stage1["adj.P.Val"] < p_cut, "gene"])
    fed_set  = set(fed.loc[fed["adj.P.Val"] < p_cut, "gene"])

    try:
        from matplotlib_venn import venn3
        fig, ax = plt.subplots(figsize=(5, 4.4))
        v = venn3([base_set, s1_set, fed_set],
                   set_labels=("R baseline", "Stage 1\n(direct)", "Stage 2\n(Flower)"),
                   set_colors=(C_BASELINE, C_STAGE1, C_FLOWER),
                   alpha=0.6, ax=ax)
        ax.set_title(f"DEG overlap (adj. $P$ < {p_cut}) — {dataset_name}",
                     fontweight="bold", loc="left")
        # Format counts with thousands separators
        for region in ("100", "010", "001", "110", "101", "011", "111"):
            label = v.get_label_by_id(region)
            if label is not None:
                try:
                    label.set_text(f"{int(label.get_text()):,}")
                except ValueError:
                    pass
        for lab in v.set_labels:
            if lab is not None:
                lab.set_fontsize(9)
                lab.set_fontweight("bold")
    except ImportError:
        # Fallback: bar chart of intersections
        fig, ax = plt.subplots(figsize=(5, 4.4))
        cats = ["base only", "S1 only", "S2 only",
                "base ∩ S1", "base ∩ S2", "S1 ∩ S2", "all three"]
        vals = [
            len(base_set - s1_set - fed_set),
            len(s1_set - base_set - fed_set),
            len(fed_set - base_set - s1_set),
            len(base_set & s1_set - fed_set),
            len(base_set & fed_set - s1_set),
            len(s1_set & fed_set - base_set),
            len(base_set & s1_set & fed_set),
        ]
        ax.barh(cats, vals, color=C_FLOWER, alpha=0.7)
        ax.set_xlabel("Number of genes")
        ax.set_title(f"DEG overlap — {dataset_name}", fontweight="bold")

    fig.savefig(out_path)
    plt.close(fig)
    print(f"  saved {out_path}")


# ---------------------------------------------------------- 
# FIG 4: MA plot
# ---------------------------------------------------------- 
def fig4_ma(fed, dataset_name, out_path, p_cut=0.05):
    if "AveExpr" not in fed.columns:
        print(f"  skipped {out_path} (no AveExpr column)")
        return
    df = fed.copy()
    sig = df["adj.P.Val"] < p_cut

    fig, ax = plt.subplots(figsize=(5.5, 4))
    ax.scatter(df.loc[~sig, "AveExpr"], df.loc[~sig, "logFC"],
                s=2, alpha=0.25, color=C_NS, rasterized=True, label=f"NS ({(~sig).sum():,})")
    ax.scatter(df.loc[sig, "AveExpr"], df.loc[sig, "logFC"],
                s=4, alpha=0.6, color=C_FLOWER, rasterized=True,
                label=f"Sig. (adj. P < {p_cut}) ({sig.sum():,})")
    ax.axhline(0, color="k", linewidth=0.6, alpha=0.6)
    ax.set_xlabel("Average log$_2$ expression")
    ax.set_ylabel("log$_2$ fold-change")
    ax.set_title(f"MA plot — Flower / {dataset_name}",
                 fontweight="bold", loc="left")
    ax.legend(loc="best", framealpha=0.9, edgecolor="#cccccc")
    ax.grid(True, color=C_GRID, linewidth=0.5)
    ax.set_axisbelow(True)
    fig.savefig(out_path)
    plt.close(fig)
    print(f"  saved {out_path}")


# ---------------------------------------------------------- 
# FIG 5: P-value histograms
# ---------------------------------------------------------- 
def fig5_pvalue_hist(base, fed, dataset_name, out_path):
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.4))
    bins = np.linspace(0, 1, 51)
    axes[0].hist(base["P.Value"].dropna(), bins=bins,
                  color=C_BASELINE, alpha=0.7, edgecolor="white", linewidth=0.3)
    axes[0].set_title("R baseline", fontweight="bold", loc="left")
    axes[1].hist(fed["P.Value"].dropna(), bins=bins,
                  color=C_FLOWER, alpha=0.7, edgecolor="white", linewidth=0.3)
    axes[1].set_title("Flower", fontweight="bold", loc="left")
    for ax in axes:
        ax.set_xlabel("$P$-value")
        ax.set_ylabel("Number of genes")
        ax.grid(True, color=C_GRID, linewidth=0.5)
        ax.set_axisbelow(True)
    fig.suptitle(f"$P$-value distribution — {dataset_name}",
                  fontsize=11, fontweight="bold", y=1.02)
    fig.savefig(out_path)
    plt.close(fig)
    print(f"  saved {out_path}")


# ---------------------------------------------------------- 
# FIG 6: side-by-side concordance bar chart
# ---------------------------------------------------------- 
def _metrics(base, fed, p_cut=0.05):
    m = base.merge(fed, on="gene", suffixes=("_b", "_f"))
    valid = m[["logFC_b", "logFC_f"]].notna().all(axis=1)
    m = m[valid]
    r = np.corrcoef(m["logFC_b"], m["logFC_f"])[0, 1]
    rho = pd.DataFrame({"a": safe_log10p(m["P.Value_b"]),
                        "b": safe_log10p(m["P.Value_f"])}
                       ).corr(method="spearman").iloc[0, 1]
    b = set(m.loc[m["adj.P.Val_b"] < p_cut, "gene"])
    f = set(m.loc[m["adj.P.Val_f"] < p_cut, "gene"])
    inter = len(b & f); union = len(b | f) or 1
    jacc = inter / union
    prec = inter / len(f) if f else 1.0
    rec = inter / len(b) if b else 1.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0
    bs = m.sort_values("P.Value_b")["gene"].tolist()
    fs = m.sort_values("P.Value_f")["gene"].tolist()
    top100 = len(set(bs[:100]) & set(fs[:100])) / 100
    return {"Pearson r\n(log2FC)": r,
            "Spearman ρ\n(-log10 P)": rho,
            "Jaccard\n(DEGs)": jacc, "F1\n(DEGs)": f1,
            "Top-100\noverlap": top100}


def fig6_concordance(bot_base, bot_fed, brca_base, brca_fed, out_path):
    bot_m = _metrics(bot_base, bot_fed)
    brca_m = _metrics(brca_base, brca_fed)
    metrics = list(bot_m.keys())
    bot_vals = [bot_m[k] for k in metrics]
    brca_vals = [brca_m[k] for k in metrics]

    x = np.arange(len(metrics))
    width = 0.38
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    b1 = ax.bar(x - width/2, bot_vals, width, color=C_FLOWER,
                 alpha=0.85, label="Bottomly", edgecolor="white", linewidth=0.5)
    b2 = ax.bar(x + width/2, brca_vals, width, color=C_BASELINE,
                 alpha=0.85, label="BRCA", edgecolor="white", linewidth=0.5)

    for bar, val in zip(b1, bot_vals):
        ax.text(bar.get_x() + bar.get_width()/2, val + 0.01,
                f"{val:.3f}", ha="center", va="bottom", fontsize=7)
    for bar, val in zip(b2, brca_vals):
        ax.text(bar.get_x() + bar.get_width()/2, val + 0.01,
                f"{val:.3f}", ha="center", va="bottom", fontsize=7)

    ax.set_xticks(x); ax.set_xticklabels(metrics, fontsize=8)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Score")
    ax.set_title("Flower vs R-limma+UQ centralized baseline",
                 fontweight="bold", loc="left")
    ax.legend(loc="lower right", framealpha=0.9, edgecolor="#cccccc")
    ax.grid(True, axis="y", color=C_GRID, linewidth=0.5)
    ax.set_axisbelow(True)
    fig.savefig(out_path)
    plt.close(fig)
    print(f"  saved {out_path}")


# ---------------------------------------------------------- 
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bottomly-baseline", required=True)
    ap.add_argument("--bottomly-stage1", required=True)
    ap.add_argument("--bottomly-flower", required=True)
    ap.add_argument("--brca-baseline", required=True)
    ap.add_argument("--brca-stage1", required=True)
    ap.add_argument("--brca-flower", required=True)
    ap.add_argument("--out-dir", default="figures")
    args = ap.parse_args()

    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)

    print("[load] Bottomly...")
    bot_base = load(args.bottomly_baseline)
    bot_s1   = load(args.bottomly_stage1)
    bot_fed  = load(args.bottomly_flower)
    print(f"  R baseline:   {len(bot_base)} genes")
    print(f"  Stage 1:      {len(bot_s1)} genes")
    print(f"  Stage 2:      {len(bot_fed)} genes")

    print("[load] BRCA...")
    brca_base = load(args.brca_baseline)
    brca_s1   = load(args.brca_stage1)
    brca_fed  = load(args.brca_flower)
    print(f"  R baseline:   {len(brca_base)} genes")
    print(f"  Stage 1:      {len(brca_s1)} genes")
    print(f"  Stage 2:      {len(brca_fed)} genes")

    print("\n[plot] generating figures...")
    fig1_scatter(bot_base, bot_fed, "Bottomly", out / "fig1_scatter_bottomly.png")
    fig1_scatter(brca_base, brca_fed, "BRCA",    out / "fig1_scatter_brca.png")
    fig2_volcano(bot_fed, "Bottomly",            out / "fig2_volcano_bottomly.png")
    fig2_volcano(brca_fed, "BRCA",               out / "fig2_volcano_brca.png")
    fig3_venn(bot_base, bot_s1, bot_fed, "Bottomly", out / "fig3_venn_bottomly.png")
    fig3_venn(brca_base, brca_s1, brca_fed, "BRCA",   out / "fig3_venn_brca.png")
    fig4_ma(bot_fed, "Bottomly",                 out / "fig4_ma_bottomly.png")
    fig4_ma(brca_fed, "BRCA",                    out / "fig4_ma_brca.png")
    fig5_pvalue_hist(bot_base, bot_fed, "Bottomly", out / "fig5_pvalue_bottomly.png")
    fig5_pvalue_hist(brca_base, brca_fed, "BRCA",    out / "fig5_pvalue_brca.png")
    fig6_concordance(bot_base, bot_fed, brca_base, brca_fed,
                      out / "fig6_concordance_summary.png")

    print(f"\nAll figures saved to {out}/")


if __name__ == "__main__":
    main()
