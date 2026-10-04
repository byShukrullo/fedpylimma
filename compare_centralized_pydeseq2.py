"""
compare_centralized_pydeseq2.py
================================
TAQQOSLASH 1: fedpylimma (centralized / pooled) vs PyDESeq2

Ikkalasi ham Python, ikkalasi ham centralized.
Farqi: fedpylimma = limma-voom (linear model)
       PyDESeq2   = DESeq2 (negative binomial GLM)

O'lchaydi:
  - runtime (wall-clock, har tool)
  - DEG concordance (Jaccard, F1, Pearson r log2FC)

Ishga tushirish (fedlimma/.venv ichida):
  python compare_centralized_pydeseq2.py \\
      --counts ../federated-dea-comparison/data/bottomly_counts_filtered.txt \\
      --meta   ../federated-dea-comparison/data/bottomly_metadata.txt \\
      --group-col strain --reference B6 --treatment D2 \\
      --dataset Bottomly --out bottomly_compare1.json

Eslatma: fedlimma_core.py shu papkada (yoki PYTHONPATH da) bo'lishi kerak.
"""

import argparse
import time
import json
from pathlib import Path

import numpy as np
import pandas as pd

from fedlimma_core import FedLimmaClient, run_fedlimma


# ----------------------------------------------------------
# Loaders (run_real_dataset.py bilan bir xil mantiq)
# ----------------------------------------------------------
def _sep(path):
    return "\t" if Path(path).suffix in (".tsv", ".txt") else ","


def load_counts(path):
    df = pd.read_csv(path, sep=_sep(path), index_col=0)
    return df.round().astype(int)


def load_meta(path):
    df = pd.read_csv(path, sep=_sep(path), index_col=0)
    if len(df.columns):
        c0 = df.columns[0]
        if df[c0].astype(str).tolist() == df.index.astype(str).tolist():
            df = df.drop(columns=[c0])
    return df


def prep(counts, meta, group_col, reference, treatment, subset_n=None, seed=42):
    common = [s for s in counts.columns if s in meta.index]
    counts, meta = counts[common], meta.loc[common]
    g = meta[group_col].astype(str)
    keep = g.isin([reference, treatment])
    counts, meta, g = counts.loc[:, keep.values], meta.loc[keep.values], g[keep]
    # optional balanced subset (BRCA n=200 kabi)
    if subset_n is not None:
        rng = np.random.default_rng(seed)
        gi = (g == treatment).astype(int).values
        ref_idx = np.where(gi == 0)[0]
        tx_idx = np.where(gi == 1)[0]
        rng.shuffle(ref_idx); rng.shuffle(tx_idx)
        half = subset_n // 2
        sel = sorted(np.concatenate([ref_idx[:half], tx_idx[:half]]).tolist())
        counts, meta, g = counts.iloc[:, sel], meta.iloc[sel], g.iloc[sel]
    return counts, meta, g


# ----------------------------------------------------------
# fedpylimma centralized (pooled = 1 client)
# ----------------------------------------------------------
def run_fedpylimma_centralized(counts, g, treatment):
    group_int = (g == treatment).astype(int).values
    design = pd.DataFrame(
        {"intercept": np.ones(len(g), dtype=int), "group": group_int},
        index=counts.columns,
    )
    client = FedLimmaClient(counts.copy(), design, name="pooled")
    t0 = time.perf_counter()
    table, _ = run_fedlimma([client], design_cols=["intercept", "group"],
                            contrast_idx=1)
    elapsed = time.perf_counter() - t0
    out = table[["gene", "logFC", "P.Value", "adj.P.Val"]].copy()
    return out, elapsed


# ----------------------------------------------------------
# PyDESeq2 centralized
# ----------------------------------------------------------
def run_pydeseq2(counts, g, reference, treatment):
    from pydeseq2.dds import DeseqDataSet
    from pydeseq2.ds import DeseqStats

    # PyDESeq2 wants samples x genes, plus a metadata frame
    counts_t = counts.T  # [samples x genes]
    metadata = pd.DataFrame({"condition": g.values}, index=counts.columns)

    t0 = time.perf_counter()
    dds = DeseqDataSet(
        counts=counts_t,
        metadata=metadata,
        design="~condition",
        ref_level=["condition", reference],
        quiet=True,
    )
    dds.deseq2()
    stat = DeseqStats(dds, contrast=["condition", treatment, reference],
                      quiet=True)
    stat.summary()
    elapsed = time.perf_counter() - t0

    res = stat.results_df.reset_index()
    res.columns = [str(c) for c in res.columns]
    gene_col = res.columns[0]
    out = pd.DataFrame({
        "gene": res[gene_col].astype(str),
        "logFC": res["log2FoldChange"],
        "P.Value": res["pvalue"],
        "adj.P.Val": res["padj"],
    })
    return out, elapsed


# ----------------------------------------------------------
# Concordance
# ----------------------------------------------------------
def concordance(a, b, cutoff=0.05):
    m = a.merge(b, on="gene", suffixes=("_lim", "_des"))
    m = m[m[["logFC_lim", "logFC_des"]].notna().all(axis=1)]
    r = np.corrcoef(m["logFC_lim"], m["logFC_des"])[0, 1]
    rho = m[["P.Value_lim", "P.Value_des"]].rank().corr(
        method="spearman").iloc[0, 1]
    deg_a = set(m.loc[m["adj.P.Val_lim"] < cutoff, "gene"])
    deg_b = set(m.loc[m["adj.P.Val_des"] < cutoff, "gene"])
    inter, union = deg_a & deg_b, deg_a | deg_b
    jacc = len(inter) / len(union) if union else 1.0
    prec = len(inter) / len(deg_a) if deg_a else 1.0
    rec = len(inter) / len(deg_b) if deg_b else 1.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    return {"n_common": len(m), "pearson_r_lfc": r, "spearman_rank": rho,
            "jaccard": jacc, "f1": f1,
            "n_deg_fedpylimma": len(deg_a), "n_deg_pydeseq2": len(deg_b),
            "n_deg_shared": len(inter)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--counts", required=True)
    ap.add_argument("--meta", required=True)
    ap.add_argument("--group-col", required=True)
    ap.add_argument("--reference", required=True)
    ap.add_argument("--treatment", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--subset-n", type=int, default=None,
                    help="balanced subset size (BRCA uchun 200)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    print(f"\n{'='*60}\n TAQQOSLASH 1: {args.dataset}\n"
          f" fedpylimma (centralized) vs PyDESeq2\n{'='*60}")
    counts = load_counts(args.counts)
    meta = load_meta(args.meta)
    counts, meta, g = prep(counts, meta, args.group_col,
                           args.reference, args.treatment,
                           subset_n=args.subset_n)
    print(f"  genes={counts.shape[0]}  samples={counts.shape[1]}  "
          f"({(g==args.reference).sum()} {args.reference}, "
          f"{(g==args.treatment).sum()} {args.treatment})")

    print("\n[1/2] fedpylimma centralized...")
    lim_tbl, lim_time = run_fedpylimma_centralized(counts, g, args.treatment)
    print(f"      runtime: {lim_time:.2f}s  genes_out: {len(lim_tbl)}")

    print("\n[2/2] PyDESeq2...")
    des_tbl, des_time = run_pydeseq2(counts, g, args.reference, args.treatment)
    print(f"      runtime: {des_time:.2f}s  genes_out: {len(des_tbl)}")

    print("\n[concordance]")
    conc = concordance(lim_tbl, des_tbl)
    for k, v in conc.items():
        print(f"      {k:22s} {v}")

    result = {
        "dataset": args.dataset,
        "n_genes": int(counts.shape[0]),
        "n_samples": int(counts.shape[1]),
        "runtime": {
            "fedpylimma_centralized_s": lim_time,
            "pydeseq2_s": des_time,
            "speedup_fedpylimma_vs_pydeseq2": des_time / lim_time,
        },
        "concordance": conc,
    }
    with open(args.out, "w") as f:
        json.dump(result, f, indent=2, default=float)
    print(f"\n[saved] {args.out}")
    print(f"\n  SUMMARY:")
    print(f"    fedpylimma: {lim_time:.2f}s   PyDESeq2: {des_time:.2f}s")
    print(f"    Pearson r (log2FC): {conc['pearson_r_lfc']:.4f}   "
          f"F1: {conc['f1']:.4f}")


if __name__ == "__main__":
    main()
