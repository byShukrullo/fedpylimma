"""
compare_two.py
===============
Compare two result CSVs (e.g., R baseline vs Flower output, or
Stage 1 vs Stage 2) and print a concordance report.

Usage:
    python compare_two.py <baseline.csv> <fed.csv>
"""
import sys
import numpy as np
import pandas as pd


def load(path):
    df = pd.read_csv(path)
    # standardize column names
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
    return df[["gene", "logFC", "P.Value", "adj.P.Val"]]


def main():
    if len(sys.argv) != 3:
        print("Usage: python compare_two.py <baseline.csv> <fed.csv>")
        sys.exit(1)

    base = load(sys.argv[1])
    fed = load(sys.argv[2])
    m = base.merge(fed, on="gene", suffixes=("_base", "_fed"))
    n = len(m)
    print(f"\nFiles:")
    print(f"  baseline:  {sys.argv[1]}  ({len(base)} genes)")
    print(f"  fed:       {sys.argv[2]}  ({len(fed)} genes)")
    print(f"  merged:    {n} genes")

    valid = m[["logFC_base", "logFC_fed"]].notna().all(axis=1)
    mv = m[valid]

    r_lfc = np.corrcoef(mv["logFC_fed"], mv["logFC_base"])[0, 1]
    rho_lfc = mv[["logFC_fed", "logFC_base"]].corr(method="spearman").iloc[0, 1]
    mae = (mv["logFC_fed"] - mv["logFC_base"]).abs().mean()
    rmse = np.sqrt(((mv["logFC_fed"] - mv["logFC_base"]) ** 2).mean())

    rank_fed = mv["P.Value_fed"].rank()
    rank_base = mv["P.Value_base"].rank()
    rho_rank = pd.concat([rank_fed, rank_base], axis=1).corr(method="spearman").iloc[0, 1]

    cutoff = 0.05
    fed_deg = set(mv.loc[mv["adj.P.Val_fed"] < cutoff, "gene"])
    base_deg = set(mv.loc[mv["adj.P.Val_base"] < cutoff, "gene"])
    inter = fed_deg & base_deg
    union = fed_deg | base_deg
    jacc = len(inter) / len(union) if union else 1.0
    prec = len(inter) / len(fed_deg) if fed_deg else 1.0
    rec = len(inter) / len(base_deg) if base_deg else 1.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0

    base_sorted = mv.sort_values("P.Value_base")["gene"].tolist()
    fed_sorted = mv.sort_values("P.Value_fed")["gene"].tolist()

    print("\n" + "=" * 56)
    print(f"  log2FC Pearson r:       {r_lfc:.6f}")
    print(f"  log2FC Spearman rho:    {rho_lfc:.6f}")
    print(f"  log2FC MAE:             {mae:.4e}")
    print(f"  log2FC RMSE:            {rmse:.4e}")
    print(f"  P-value rank Spearman:  {rho_rank:.6f}")
    print()
    print(f"  DEGs (adj.p < {cutoff}):")
    print(f"    baseline:             {len(base_deg)}")
    print(f"    fed:                  {len(fed_deg)}")
    print(f"    intersection:         {len(inter)}")
    print(f"    Jaccard:              {jacc:.4f}")
    print(f"    Precision:            {prec:.4f}")
    print(f"    Recall:               {rec:.4f}")
    print(f"    F1:                   {f1:.4f}")
    print()
    print(f"  Top-K overlap (by P.Value):")
    for k in (50, 100, 200, 500, 1000):
        if k > n:
            continue
        ov = len(set(base_sorted[:k]) & set(fed_sorted[:k]))
        print(f"    top-{k:<5d}           {ov}/{k}  ({ov/k:.3f})")
    print("=" * 56)


if __name__ == "__main__":
    main()
