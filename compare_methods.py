"""
compare_methods.py
===================
DEG-only comparison between two differential-expression methods.

WHY DEG-ONLY?
    limma/voom and DESeq2 use different statistical models
    (Gaussian on log-CPM vs Negative Binomial). Their logFC values
    are on similar but not identical scales, and their P-values
    come from different distributions. So comparing logFC or P-value
    directly is statistically misleading.

    What IS meaningful: do the two methods agree on which genes
    are differentially expressed?

This script reports:
    - DEG set overlap (Jaccard, precision, recall, F1)
    - Top-K ranking concordance
    - DEG count comparison
    - direction agreement (up/down) for shared DEGs

Usage:
    python compare_methods.py method_A.csv method_B.csv \
        --name-a "Flower-limma" --name-b "FedPyDESeq2" \
        --output report.txt
"""
import argparse
import sys
import numpy as np
import pandas as pd


def load(path: str) -> pd.DataFrame:
    """Load and standardize a result CSV."""
    df = pd.read_csv(path)
    rename = {}
    for c in df.columns:
        cl = c.lower()
        if cl in ("logfc", "log2foldchange", "log2fc", "lfc"):
            rename[c] = "logFC"
        elif cl in ("p.value", "pvalue", "p_value", "pval"):
            rename[c] = "P.Value"
        elif cl in ("adj.p.val", "padj", "fdr", "qvalue"):
            rename[c] = "adj.P.Val"
        elif cl in ("gene", "gene_id", "ensembl_id", "geneid"):
            rename[c] = "gene"
    df = df.rename(columns=rename)
    if "gene" not in df.columns:
        df = df.rename(columns={df.columns[0]: "gene"})
    df["gene"] = df["gene"].astype(str)
    keep = [c for c in ["gene", "logFC", "P.Value", "adj.P.Val"] if c in df.columns]
    return df[keep]


def strip_version(gene_ids):
    """Strip Ensembl version suffix: ENSG00000123456.7 -> ENSG00000123456"""
    return [g.split(".")[0] for g in gene_ids]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("file_a", help="Method A results CSV")
    ap.add_argument("file_b", help="Method B results CSV")
    ap.add_argument("--name-a", default="Method A")
    ap.add_argument("--name-b", default="Method B")
    ap.add_argument("--adj-p", type=float, default=0.05)
    ap.add_argument("--lfc", type=float, default=0.0,
                    help="Optional |logFC| threshold (default 0 = ignore)")
    ap.add_argument("--strip-version", action="store_true",
                    help="Strip Ensembl version (.N suffix) before matching")
    ap.add_argument("--output", default=None,
                    help="Save report to file (default: stdout only)")
    args = ap.parse_args()

    a = load(args.file_a)
    b = load(args.file_b)
    print(f"\n[load] {args.name_a}: {len(a):,} genes from {args.file_a}")
    print(f"[load] {args.name_b}: {len(b):,} genes from {args.file_b}")

    if args.strip_version:
        a["gene"] = strip_version(a["gene"])
        b["gene"] = strip_version(b["gene"])
        print("[match] Stripped Ensembl version suffixes (.N) before matching")

    merged = a.merge(b, on="gene", suffixes=("_a", "_b"))
    n = len(merged)
    print(f"[match] {n:,} genes in common")
    if n == 0:
        print("\nERROR: No gene IDs match between the two files.")
        print(f"  A examples: {a['gene'].head(3).tolist()}")
        print(f"  B examples: {b['gene'].head(3).tolist()}")
        print("\nTry --strip-version if one uses Ensembl version (.N) suffix")
        sys.exit(1)

    # ----- DEG sets (universe: shared genes only, fair comparison) -----
    if args.lfc > 0:
        sig_a = (merged["adj.P.Val_a"] < args.adj_p) & (merged["logFC_a"].abs() >= args.lfc)
        sig_b = (merged["adj.P.Val_b"] < args.adj_p) & (merged["logFC_b"].abs() >= args.lfc)
        criterion = f"adj.P < {args.adj_p} AND |logFC| >= {args.lfc}"
    else:
        sig_a = merged["adj.P.Val_a"] < args.adj_p
        sig_b = merged["adj.P.Val_b"] < args.adj_p
        criterion = f"adj.P < {args.adj_p}"

    deg_a = set(merged.loc[sig_a, "gene"])
    deg_b = set(merged.loc[sig_b, "gene"])
    inter = deg_a & deg_b
    union = deg_a | deg_b

    jacc = len(inter) / len(union) if union else 1.0
    prec_a = len(inter) / len(deg_a) if deg_a else 1.0
    prec_b = len(inter) / len(deg_b) if deg_b else 1.0
    f1 = 2 * prec_a * prec_b / (prec_a + prec_b) if (prec_a + prec_b) else 0.0

    # ----- Direction agreement for shared DEGs -----
    if "logFC" in merged.columns or ("logFC_a" in merged.columns
                                       and "logFC_b" in merged.columns):
        shared = merged[merged["gene"].isin(inter)]
        # both up or both down
        agree = ((shared["logFC_a"] > 0) == (shared["logFC_b"] > 0)).sum()
        disagree = len(shared) - agree
        dir_agree_pct = agree / len(shared) * 100 if len(shared) else 0
    else:
        agree = disagree = 0
        dir_agree_pct = float("nan")

    # ----- Top-K ranking concordance -----
    ranked_a = merged.sort_values("P.Value_a")["gene"].tolist()
    ranked_b = merged.sort_values("P.Value_b")["gene"].tolist()
    topk_results = []
    for k in (50, 100, 200, 500, 1000):
        if k > n:
            continue
        ov = len(set(ranked_a[:k]) & set(ranked_b[:k]))
        topk_results.append((k, ov, ov / k))

    # ----- Build report -----
    lines = []
    p = lines.append
    p("")
    p("=" * 60)
    p(f"  METHOD-vs-METHOD DEG COMPARISON")
    p("=" * 60)
    p(f"  {args.name_a}  vs  {args.name_b}")
    p("")
    p(f"  Genes loaded:    A={len(a):,}   B={len(b):,}")
    p(f"  Common genes:    {n:,}")
    p(f"  DEG criterion:   {criterion}")
    p("")
    p(f"  DEG counts (within {n:,} shared genes):")
    p(f"    {args.name_a}:       {len(deg_a):,}")
    p(f"    {args.name_b}:       {len(deg_b):,}")
    p(f"    Intersection:        {len(inter):,}")
    p(f"    Union:               {len(union):,}")
    p(f"    {args.name_a} only:  {len(deg_a - deg_b):,}")
    p(f"    {args.name_b} only:  {len(deg_b - deg_a):,}")
    p("")
    p(f"  Overlap metrics:")
    p(f"    Jaccard index:                     {jacc:.4f}")
    p(f"    Precision (A→B agreement):         {prec_a:.4f}")
    p(f"    Precision (B→A agreement):         {prec_b:.4f}")
    p(f"    F1 score (symmetric):              {f1:.4f}")
    if not np.isnan(dir_agree_pct):
        p("")
        p(f"  Direction agreement for shared DEGs:")
        p(f"    Same sign (up/up or down/down):    {agree:,} ({dir_agree_pct:.1f}%)")
        p(f"    Opposite sign (disagreement):      {disagree:,}")
    p("")
    p(f"  Top-K ranking concordance (sorted by P-value):")
    for k, ov, frac in topk_results:
        p(f"    top-{k:<5d}                {ov:>4d}/{k:<4d}   ({frac:.3f})")
    p("")
    p("=" * 60)
    p("  NOTE: logFC and P-values are NOT directly comparable when")
    p("  the two methods use different statistical models (e.g.")
    p("  limma=Gaussian, DESeq2=Negative Binomial). What matters")
    p("  is whether they agree on biological conclusions: which")
    p("  genes are DE, in which direction.")
    p("=" * 60)

    report = "\n".join(lines)
    print(report)
    if args.output:
        with open(args.output, "w") as f:
            f.write(report + "\n")
        print(f"\n[save] report → {args.output}")


if __name__ == "__main__":
    main()
