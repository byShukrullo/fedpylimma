#!/usr/bin/env python3
"""
Multi-group scatter panel: federated versus R limma logFC, one panel per contrast.
GSE63310 (3 contrast) va GSE60450 (3 contrast) — bitta panelда.

Usage, from the fedlimma directory:
  python plot_multigroup.py --out figures_thesis/fig_multigroup.png \
    --pair "GSE63310: Basal vs LP|<R.csv>|<fed.csv>" \
    --pair "GSE63310: Basal vs ML|<R.csv>|<fed.csv>" ...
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

def load_pair(rp, pp):
    R = pd.read_csv(rp); P = pd.read_csv(pp)
    gR, gP = gene_col(R), gene_col(P)
    lR = pick(R.columns, ['logFC','log2FoldChange','log2FC'])
    lP = pick(P.columns, ['logFC','log2FoldChange','log2FC'])
    R = R.rename(columns={gR:'gene', lR:'lfc'}); P = P.rename(columns={gP:'gene', lP:'lfc'})
    R['gene'] = R['gene'].astype(str); P['gene'] = P['gene'].astype(str)
    m = R[['gene','lfc']].merge(P[['gene','lfc']], on='gene', suffixes=('_R','_py'))
    return m

ap = argparse.ArgumentParser()
ap.add_argument('--pair', action='append', required=True,
                help='"Label|R.csv|fed.csv" formatда, bir necha marta')
ap.add_argument('--out', default='fig_multigroup.png')
ap.add_argument('--ncol', type=int, default=3)
a = ap.parse_args()

pairs = []
for p in a.pair:
    parts = p.split('|')
    if len(parts) != 3:
        raise SystemExit(f"bad --pair format: {p}")
    pairs.append((parts[0].strip(), os.path.expanduser(parts[1].strip()),
                  os.path.expanduser(parts[2].strip())))

n = len(pairs); ncol = min(a.ncol, n); nrow = int(np.ceil(n/ncol))
fig, axes = plt.subplots(nrow, ncol, figsize=(3.0*ncol, 3.0*nrow), squeeze=False)

for k, (label, rp, pp) in enumerate(pairs):
    ax = axes[k//ncol][k%ncol]
    m = load_pair(rp, pp)
    r = np.corrcoef(m['lfc_R'], m['lfc_py'])[0,1]
    ax.scatter(m['lfc_R'], m['lfc_py'], s=1.5, alpha=0.25, color="#2c6fbb", rasterized=True)
    lim = [min(m['lfc_R'].min(), m['lfc_py'].min()), max(m['lfc_R'].max(), m['lfc_py'].max())]
    ax.plot(lim, lim, 'k--', lw=0.8, alpha=0.6)
    ax.set_xlim(lim); ax.set_ylim(lim)
    ax.set_title(label, fontweight='bold', loc='left')
    ax.text(0.05, 0.93, f"$r$ = {r:.4f}\n$n$ = {len(m):,}", transform=ax.transAxes,
            va='top', fontsize=7.5, bbox=dict(fc='white', ec='0.8', alpha=0.9, pad=2))
    ax.set_xlabel("log$_2$FC (R limma)"); ax.set_ylabel("log$_2$FC (federated)")
    print(f"  {label}: r={r:.6f}, n={len(m)}")

for k in range(n, nrow*ncol):
    axes[k//ncol][k%ncol].axis('off')
fig.tight_layout()
fig.savefig(a.out)
print(f"[saved] {a.out}")
