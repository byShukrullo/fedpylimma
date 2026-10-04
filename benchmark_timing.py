#!/usr/bin/env python3
"""
Benchmark: pylimma (centralized) vs PyDESeq2 vs R limma.
Wall-clock, 5x takror, mean +/- SD. Protokolga mos, izchil ta'rif.

Run from the fedlimma directory, inside .venv:
  python benchmark_timing.py \
    --counts ~/federated-dea-comparison/data/brca_counts_cpmfilt.txt \
    --meta   ~/federated-dea-comparison/data/brca_metadata.txt \
    --group-col condition --reference Normal --treatment Tumor \
    --r-timing ~/federated-dea-comparison/results/limma_timing_brca.txt \
    --name TCGA-BRCA --reps 5
"""
import argparse, time, os
import numpy as np, pandas as pd

def load(counts_p, meta_p, group_col, ref, tx):
    counts = pd.read_csv(counts_p, sep='\t', index_col=0)
    meta = pd.read_csv(meta_p, sep='\t', index_col=0)
    common = [s for s in counts.columns if s in meta.index]
    counts = counts[common]
    g = meta.loc[common, group_col].astype(str)
    # reference and treatment groups only
    keep = g.isin([ref, tx])
    counts = counts.loc[:, keep.values]; g = g[keep]
    gi = (g == tx).astype(int).values
    return counts, gi

def time_pylimma(counts, gi, reps):
    from fedlimma_core import FedLimmaClient, run_fedlimma
    design = pd.DataFrame({"intercept": np.ones(len(gi), dtype=int), "group": gi})
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        client = FedLimmaClient(counts.values, design, group_col="group")
        run_fedlimma([client], design_cols=["intercept", "group"])
        ts.append(time.perf_counter() - t0)
    return np.array(ts)

def time_pydeseq2(counts, gi, reps):
    from pydeseq2.dds import DeseqDataSet
    from pydeseq2.ds import DeseqStats
    cnt = counts.T  # samples x genes
    cnt = cnt.round().astype(int)
    md = pd.DataFrame({"condition": ["B" if x else "A" for x in gi]}, index=cnt.index)
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        dds = DeseqDataSet(counts=cnt, metadata=md, design_factors="condition", quiet=True)
        dds.deseq2()
        st = DeseqStats(dds, quiet=True); st.summary()
        ts.append(time.perf_counter() - t0)
    return np.array(ts)

def fmt(a): return f"{a.mean():.3f} +/- {a.std():.3f} s"

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--counts', required=True); ap.add_argument('--meta', required=True)
    ap.add_argument('--group-col', required=True)
    ap.add_argument('--reference', required=True); ap.add_argument('--treatment', required=True)
    ap.add_argument('--r-timing', default=None)
    ap.add_argument('--name', default='dataset'); ap.add_argument('--reps', type=int, default=5)
    a = ap.parse_args()

    counts, gi = load(a.counts, a.meta, a.group_col, a.reference, a.treatment)
    print(f"[{a.name}] {counts.shape[0]} genes x {counts.shape[1]} samples "
          f"({int((gi==0).sum())} {a.reference}, {int((gi==1).sum())} {a.treatment})")

    print(f"[{a.name}] pylimma timing ({a.reps}x)...")
    t_py = time_pylimma(counts, gi, a.reps)
    print(f"[{a.name}] PyDESeq2 timing ({a.reps}x)...")
    t_de = time_pydeseq2(counts, gi, a.reps)

    r_t = None
    if a.r_timing and os.path.exists(os.path.expanduser(a.r_timing)):
        vals = [float(x) for x in open(os.path.expanduser(a.r_timing)).read().split() if x.strip()]
        r_t = vals[0] if vals else None

    print("\n" + "="*56)
    print(f"  BENCHMARK — {a.name}  (wall-clock, {a.reps}x)")
    print("="*56)
    print(f"  pylimma   : {fmt(t_py)}")
    print(f"  PyDESeq2  : {fmt(t_de)}")
    print(f"  Test 1 speedup (PyDESeq2 / pylimma): {t_de.mean()/t_py.mean():.1f}x")
    if r_t:
        print(f"  R limma   : {r_t:.3f} s  (from file)")
        print(f"  Test 3 speedup (R limma / pylimma): {r_t/t_py.mean():.1f}x")
    print("="*56)

if __name__ == '__main__':
    main()
