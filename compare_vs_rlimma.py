"""
compare_vs_rlimma.py
=====================
COMPARISON 3: fedpylimma (centralized) vs the R limma baseline.

IMPORTANT: for BRCA this uses the n=200 balanced subset (seed=42), that is
EXACTLY the same samples as the R baseline. That fixes the mismatch in
run_real_dataset.py between the full 1,241 samples and the 200-sample subset.

Run from the fedlimma directory, inside fedlimma/.venv:

  # Bottomly (full):
  python compare_vs_rlimma.py \\
      --counts ../federated-dea-comparison/data/bottomly_counts_filtered.txt \\
      --meta   ../federated-dea-comparison/data/bottomly_metadata.txt \\
      --baseline ../federated-dea-comparison/results/limma_UQ_centralized_results.csv \\
      --group-col strain --reference B6 --treatment D2 \\
      --dataset Bottomly --out bottomly_compare3.json

  # BRCA (n=200 subset, seed=42):
  python compare_vs_rlimma.py \\
      --counts ../federated-dea-comparison/data/brca_counts_filtered.txt \\
      --meta   ../federated-dea-comparison/data/brca_metadata.txt \\
      --baseline ../federated-dea-comparison/results/brca_limma_UQ_centralized_results.csv \\
      --group-col condition --reference Normal --treatment Tumor \\
      --subset-n 200 --dataset BRCA --out brca_compare3.json
"""

import argparse
import time
import json
from pathlib import Path

import numpy as np
import pandas as pd

from fedlimma_core import FedLimmaClient, run_fedlimma


def _sep(path):
    return "\t" if Path(path).suffix in (".tsv", ".txt") else ","


def load_counts(path):
    return pd.read_csv(path, sep=_sep(path), index_col=0).round().astype(int)


def load_meta(path):
    df = pd.read_csv(path, sep=_sep(path), index_col=0)
    if len(df.columns):
        c0 = df.columns[0]
        if df[c0].astype(str).tolist() == df.index.astype(str).tolist():
            df = df.drop(columns=[c0])
    return df


def load_baseline(path):
    df = pd.read_csv(path)
    gene_col = next((c for c in ["gene", "gene_id", "Gene", "ID", "id"]
                     if c in df.columns), df.columns[0])
    lfc_col = next((c for c in ["log2FoldChange", "logFC", "log2FC"]
                    if c in df.columns), None)
    pv_col = next((c for c in ["pvalue", "P.Value", "PValue"]
                   if c in df.columns), None)
    pa_col = next((c for c in ["padj", "adj.P.Val", "FDR"]
                   if c in df.columns), None)
    return pd.DataFrame({
        "gene": df[gene_col].astype(str),
        "logFC": df[lfc_col],
        "P.Value": df[pv_col],
        "adj.P.Val": df[pa_col],
    })


def prep(counts, meta, group_col, reference, treatment,
         subset_n=None, seed=42, sample_list=None):
    common = [s for s in counts.columns if s in meta.index]
    counts, meta = counts[common], meta.loc[common]
    g = meta[group_col].astype(str)
    keep = g.isin([reference, treatment])
    counts, meta, g = counts.loc[:, keep.values], meta.loc[keep.values], g[keep]

    if sample_list is not None:
        # read exactly the samples R selected, so no RNG mismatch can occur
        wanted = [s.strip() for s in Path(sample_list).read_text().splitlines()
                  if s.strip()]
        present = [s for s in wanted if s in counts.columns]
        missing = len(wanted) - len(present)
        if missing:
            print(f"      OGOHLANTIRISH: {missing} sample topilmadi")
        counts = counts[present]
        meta = meta.loc[present]
        g = g[present]
    elif subset_n is not None:
        rng = np.random.default_rng(seed)
        gi = (g == treatment).astype(int).values
        ref_idx = np.where(gi == 0)[0]
        tx_idx = np.where(gi == 1)[0]
        rng.shuffle(ref_idx); rng.shuffle(tx_idx)
        half = subset_n // 2
        sel = sorted(np.concatenate([ref_idx[:half], tx_idx[:half]]).tolist())
        counts, meta, g = counts.iloc[:, sel], meta.iloc[sel], g.iloc[sel]
    return counts, meta, g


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
    return table[["gene", "logFC", "P.Value", "adj.P.Val"]].copy(), elapsed


def concordance(fed, base, cutoff=0.05, topk=(50, 100, 200, 500, 1000)):
    m = fed.merge(base, on="gene", suffixes=("_fed", "_base"))
    m = m[m[["logFC_fed", "logFC_base"]].notna().all(axis=1)]
    r = np.corrcoef(m["logFC_fed"], m["logFC_base"])[0, 1]
    rho = m[["logFC_fed", "logFC_base"]].corr(method="spearman").iloc[0, 1]
    rank_rho = m[["P.Value_fed", "P.Value_base"]].rank().corr(
        method="spearman").iloc[0, 1]
    fed_deg = set(m.loc[m["adj.P.Val_fed"] < cutoff, "gene"])
    base_deg = set(m.loc[m["adj.P.Val_base"] < cutoff, "gene"])
    inter, union = fed_deg & base_deg, fed_deg | base_deg
    jacc = len(inter) / len(union) if union else 1.0
    prec = len(inter) / len(fed_deg) if fed_deg else 1.0
    rec = len(inter) / len(base_deg) if base_deg else 1.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    base_sorted = m.sort_values("P.Value_base")["gene"].tolist()
    fed_sorted = m.sort_values("P.Value_fed")["gene"].tolist()
    topk_ov = {}
    for k in topk:
        if k <= len(m):
            ov = len(set(base_sorted[:k]) & set(fed_sorted[:k]))
            topk_ov[f"top{k}"] = f"{ov}/{k}"
    return {"n_common": len(m), "pearson_r_lfc": r, "spearman_lfc": rho,
            "pvalue_rank_spearman": rank_rho,
            "jaccard": jacc, "precision": prec, "recall": rec, "f1": f1,
            "n_deg_fedpylimma": len(fed_deg), "n_deg_rlimma": len(base_deg),
            "n_deg_shared": len(inter), "topk_overlap": topk_ov}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--counts", required=True)
    ap.add_argument("--meta", required=True)
    ap.add_argument("--baseline", required=True)
    ap.add_argument("--group-col", required=True)
    ap.add_argument("--reference", required=True)
    ap.add_argument("--treatment", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--subset-n", type=int, default=None)
    ap.add_argument("--sample-list", default=None,
                    help="file of sample IDs selected by R (r_selected_samples.txt)")
    ap.add_argument("--rlimma-time", type=float, default=None,
                    help="R limma runtime (results/limma_timing_*.txt dan)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    print(f"\n{'='*60}\n COMPARISON 3: {args.dataset}\n"
          f" fedpylimma (centralized) vs R limma\n{'='*60}")

    counts = load_counts(args.counts)
    meta = load_meta(args.meta)
    counts, meta, g = prep(counts, meta, args.group_col,
                           args.reference, args.treatment,
                           subset_n=args.subset_n,
                           sample_list=args.sample_list)
    print(f"  genes={counts.shape[0]}  samples={counts.shape[1]}  "
          f"({(g==args.reference).sum()} {args.reference}, "
          f"{(g==args.treatment).sum()} {args.treatment})")

    print("\n[1/2] fedpylimma centralized...")
    fed_tbl, fed_time = run_fedpylimma_centralized(counts, g, args.treatment)
    print(f"      runtime: {fed_time:.2f}s  genes: {len(fed_tbl)}")

    print("\n[2/2] R limma baseline yuklash...")
    base = load_baseline(args.baseline)
    print(f"      baseline rows: {len(base)}")

    print("\n[concordance]")
    conc = concordance(fed_tbl, base)
    for k, v in conc.items():
        print(f"      {k:22s} {v}")

    # R runtime'ni faylga avtomatik o'qish
    rtime = args.rlimma_time
    if rtime is None:
        tf = Path(args.baseline).parent / f"limma_timing_{args.dataset.lower()}.txt"
        if tf.exists():
            rtime = float(tf.read_text().strip())

    result = {
        "dataset": args.dataset,
        "n_genes": int(counts.shape[0]),
        "n_samples": int(counts.shape[1]),
        "runtime": {
            "fedpylimma_centralized_s": fed_time,
            "rlimma_s": rtime,
        },
        "concordance": conc,
    }
    with open(args.out, "w") as f:
        json.dump(result, f, indent=2, default=float)
    print(f"\n[saved] {args.out}")
    print(f"\n  SUMMARY:")
    rt = f"{rtime:.2f}s" if rtime else "N/A"
    print(f"    fedpylimma: {fed_time:.2f}s   R limma: {rt}")
    print(f"    Pearson r (log2FC): {conc['pearson_r_lfc']:.4f}   "
          f"F1: {conc['f1']:.4f}")


if __name__ == "__main__":
    main()
