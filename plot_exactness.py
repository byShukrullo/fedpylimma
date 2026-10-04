#!/usr/bin/env python3
"""
Exactness histogram: federated (K clients) vs pooled (1 client) per-gene farqlar.
Farqlar ~1e-14 atrofida bo'lishi kerak (floating-point aniqlik).

Avval ikki run kerak (run_real_dataset.py bilan):
  --n-clients 1  -> pooled
  --n-clients 3  -> federated

Keyin:
  python plot_exactness.py --pooled pooled.csv --federated fed.csv \
      --name Bottomly --out fig_exactness.png
Bir necha dataset uchun --set "Nom|pooled.csv|fed.csv" ni takrorlang.
"""
import argparse, os
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt

plt.rcParams.update({"font.family":"serif","font.size":9,"axes.titlesize":9.5,
    "axes.labelsize":8.5,"xtick.labelsize":7.5,"ytick.labelsize":7.5,
    "savefig.dpi":300,"savefig.bbox":"tight","axes.spines.top":False,"axes.spines.right":False})

def pick(cols, cands):
    low = {c.lower(): c for c in cols}
    for c in cands:
        if c.lower() in low: return low[c.lower()]
    return None

def gene_col(df):
    for c in ['gene','Gene','gene_id','GeneID','genes','Geneid','symbol']:
        if c in df.columns: return c
    return df.columns[0]

def load(p1, p2):
    A = pd.read_csv(p1); B = pd.read_csv(p2)
    gA, gB = gene_col(A), gene_col(B)
    lA = pick(A.columns, ['logFC','log2FoldChange']); lB = pick(B.columns, ['logFC','log2FoldChange'])
    tA = pick(A.columns, ['t','stat']);              tB = pick(B.columns, ['t','stat'])
    pA = pick(A.columns, ['P.Value','pvalue','PValue']); pB = pick(B.columns, ['P.Value','pvalue','PValue'])
    A = A.rename(columns={gA:'gene', lA:'lfc', tA:'t', pA:'p'})
    B = B.rename(columns={gB:'gene', lB:'lfc', tB:'t', pB:'p'})
    A['gene'] = A['gene'].astype(str); B['gene'] = B['gene'].astype(str)
    cols = ['gene','lfc'] + (['t'] if 't' in A.columns and 't' in B.columns else []) \
                          + (['p'] if 'p' in A.columns and 'p' in B.columns else [])
    return A[cols].merge(B[cols], on='gene', suffixes=('_pool','_fed'))

ap = argparse.ArgumentParser()
ap.add_argument('--set', action='append', required=True,
                help='"Nom|pooled.csv|federated.csv"')
ap.add_argument('--out', default='fig_exactness.png')
a = ap.parse_args()

sets = []
for s in a.set:
    parts = s.split('|')
    if len(parts) != 3: raise SystemExit(f"--set format xato: {s}")
    sets.append((parts[0].strip(), os.path.expanduser(parts[1].strip()),
                 os.path.expanduser(parts[2].strip())))

n = len(sets)
fig, axes = plt.subplots(1, n, figsize=(3.4*n, 3.0), squeeze=False)
for k, (name, pp, fp) in enumerate(sets):
    ax = axes[0][k]
    m = load(pp, fp)
    d_lfc = np.abs(m['lfc_pool'] - m['lfc_fed'])
    d_lfc = d_lfc[d_lfc > 0]                      # log10 uchun nol bo'lmagan
    if len(d_lfc) == 0:
        ax.text(0.5,0.5,"all differences\nexactly 0", ha='center', va='center',
                transform=ax.transAxes); ax.set_title(name, fontweight='bold', loc='left')
        print(f"  {name}: hamma farq aynan 0"); continue
    logd = np.log10(d_lfc)
    ax.hist(logd, bins=40, color="#2c6fbb", alpha=0.85, edgecolor='white', linewidth=0.3)
    ax.axvline(np.log10(np.finfo(float).eps), color='red', ls='--', lw=1,
               label='float64 epsilon')
    ax.set_xlabel(r"$\log_{10}|\Delta \log_2$FC$|$  (federated $-$ pooled)")
    ax.set_ylabel("Number of genes")
    ax.set_title(name, fontweight='bold', loc='left')
    ax.legend(fontsize=7)
    mx = d_lfc.max()
    ax.text(0.03, 0.95, f"max $|\\Delta|$ = {mx:.2e}\n$n$ = {len(m):,} genes",
            transform=ax.transAxes, va='top', fontsize=7.5,
            bbox=dict(fc='white', ec='0.8', alpha=0.9, pad=2))
    print(f"  {name}: max|d logFC| = {mx:.3e}, n={len(m)}, zero-diff genes={len(m)-len(d_lfc)}")

fig.tight_layout()
fig.savefig(a.out)
print(f"[saved] {a.out}")
