#!/usr/bin/env python3
"""
edgeR filterByExpr'ni to'g'ri (default) mantiq bilan hisoblaydi va
filtrlangan count matritsasini + genes.txt ni yozadi.
Ham R baseline, ham tool AYNAN shu filtrlangan matritsada ishlashi kerak.

Ishlatish:
  python prefilter_edger.py --counts brca_counts.txt --meta brca_metadata.txt \
      --group-col condition --out-counts brca_counts_edgerfilt.txt \
      --out-genes genes_brca.txt
"""
import argparse
import numpy as np, pandas as pd

def filter_by_expr(counts, group, min_count=10.0, min_total_count=15.0,
                   large_n=10, min_prop=0.7):
    # counts: genes x samples (DataFrame). group: array of length n_samples.
    lib = counts.sum(axis=0).values.astype(float)           # per-sample lib sizes
    median_lib = np.median(lib)
    cpm_cutoff = min_count / median_lib * 1e6
    cpm = counts.values / lib * 1e6                          # genes x samples
    # smallest group size, edgeR smoothing
    _, cnts = np.unique(group, return_counts=True)
    min_grp = cnts.min()
    if min_grp > large_n:
        min_sample_size = large_n + (min_grp - large_n) * min_prop
    else:
        min_sample_size = float(min_grp)
    tol = 1e-14
    keep_cpm   = (cpm >= cpm_cutoff).sum(axis=1) >= (min_sample_size - tol)
    keep_total = counts.values.sum(axis=1) >= (min_total_count - tol)
    return keep_cpm & keep_total, cpm_cutoff, min_sample_size

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--counts', required=True)
    ap.add_argument('--meta', required=True)
    ap.add_argument('--group-col', required=True)
    ap.add_argument('--min-count', type=float, default=10.0)
    ap.add_argument('--min-total-count', type=float, default=15.0)
    ap.add_argument('--out-counts', required=True)
    ap.add_argument('--out-genes', required=True)
    a = ap.parse_args()

    counts = pd.read_csv(a.counts, sep='\t', index_col=0)
    meta = pd.read_csv(a.meta, sep='\t', index_col=0)
    print(f"[load] counts {counts.shape} (genes x samples), meta {meta.shape}")
    if a.group_col not in meta.columns:
        raise SystemExit(f"group ustuni '{a.group_col}' meta'да yo'q: {list(meta.columns)}")
    # samplelarni moslash
    common = [s for s in counts.columns if s in meta.index]
    counts = counts[common]; group = meta.loc[common, a.group_col].astype(str).values
    print(f"[align] {len(common)} sample; guruhlar: {dict(zip(*np.unique(group, return_counts=True)))}")

    keep, cutoff, mss = filter_by_expr(counts, group, a.min_count, a.min_total_count)
    print(f"[filter] CPM cutoff={cutoff:.4f}, min_sample_size={mss:.1f}")
    print(f"[filter] kept {int(keep.sum())} / {len(keep)} genes")

    counts_f = counts.loc[keep]
    counts_f.to_csv(a.out_counts, sep='\t')
    pd.Series(counts_f.index).to_csv(a.out_genes, index=False, header=False)
    print(f"[save] {a.out_counts}  ({counts_f.shape[0]} genes x {counts_f.shape[1]} samples)")
    print(f"[save] {a.out_genes}")

if __name__ == '__main__':
    main()
