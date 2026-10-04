#!/usr/bin/env python3
"""
Multi-group panel: federated pairwise contrasts versus R limma-voom.

Usage:
  python plot_multigroup_full.py \
      --pair "Sheridan: Basal vs LP|R_basal_lp.csv|fed_basal_lp.csv" \
      --pair "Sheridan: Basal vs ML|R_basal_ml.csv|fed_basal_ml.csv" \
      --pair "Sheridan: LP vs ML|R_lp_ml.csv|fed_lp_ml.csv" \
      --pair "Fu: Basal V vs L|R_bv_bl.csv|fed_bv_bl.csv" \
      --pair "Fu: Luminal V vs L|R_lv_ll.csv|fed_lv_ll.csv" \
      --pair "Fu: Basal vs Luminal|R_bv_lv.csv|fed_bv_lv.csv" \
      --title "Multi-group designs" --out multigroup.png

Each --pair is "Label|R_file.csv|federated_file.csv".
Produces a scatter grid plus a summary bar panel.
"""
import argparse, sys, math
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from scipy.stats import pearsonr, spearmanr

plt.rcParams.update({"font.family":"serif","font.size":9,"axes.titlesize":9.5,
  "savefig.dpi":300,"savefig.bbox":"tight","axes.spines.top":False,"axes.spines.right":False})

ap = argparse.ArgumentParser()
ap.add_argument('--pair', action='append', required=True,
                help='"Label|R_file.csv|fed_file.csv", repeatable')
ap.add_argument('--title', default=''); ap.add_argument('--out', default='multigroup.png')
ap.add_argument('--alpha', type=float, default=0.05)
ap.add_argument('--ncol', type=int, default=3)
a = ap.parse_args()

def pick(cols, names):
    low = {c.lower(): c for c in cols}
    for n in names:
        if n.lower() in low: return low[n.lower()]
def load(path):
    d = pd.read_csv(path.strip())
    g = pick(d.columns, ['gene','gene_id','Gene','GeneID','Geneid'])
    l = pick(d.columns, ['logFC','log2FoldChange'])
    q = pick(d.columns, ['adj.P.Val','padj','FDR'])
    v = pick(d.columns, ['P.Value','pvalue'])
    if g is None or l is None:
        sys.exit(f"{path}: could not find gene / logFC columns. Found: {list(d.columns)[:8]}")
    d = d.rename(columns={g:'gene', l:'lfc', q:'adjp', v:'p'})
    d['gene'] = d['gene'].astype(str)
    keep = ['gene','lfc'] + [c for c in ('adjp','p') if c in d.columns]
    return d[keep]

pairs = []
for spec in a.pair:
    parts = spec.split('|')
    if len(parts) != 3:
        sys.exit(f'bad --pair (need "Label|R.csv|fed.csv"): {spec}')
    label, rf, ff = [x.strip() for x in parts]
    R, F = load(rf), load(ff)
    m = R.merge(F, on='gene', suffixes=('_r','_f'))
    if len(m) == 0:
        sys.exit(f"{label}: no genes in common between the two files")
    xr, xf = m['lfc_r'].to_numpy(), m['lfc_f'].to_numpy()
    rec = dict(label=label, n=len(m), xr=xr, xf=xf,
               r=pearsonr(xr, xf)[0], rho=spearmanr(xr, xf)[0])
    if 'adjp_r' in m and 'adjp_f' in m:
        sr = set(m.loc[m['adjp_r'] < a.alpha, 'gene'])
        sf = set(m.loc[m['adjp_f'] < a.alpha, 'gene'])
        inter = len(sr & sf)
        rec.update(nr=len(sr), nf=len(sf), shared=inter,
                   jac=inter/max(len(sr | sf),1),
                   f1=2*inter/max(len(sr)+len(sf),1))
    pairs.append(rec)

K = len(pairs)
ncol = min(a.ncol, K)
nrow = math.ceil(K/ncol)
fig = plt.figure(figsize=(3.7*ncol, 3.35*nrow + 3.0))
gs = fig.add_gridspec(nrow+1, ncol, height_ratios=[1]*nrow + [0.92],
                      hspace=0.48, wspace=0.30)

for i, P in enumerate(pairs):
    ax = fig.add_subplot(gs[i//ncol, i%ncol])
    ax.scatter(P['xr'], P['xf'], s=2.5, c='#2c6fbb', alpha=.35, rasterized=True)
    lim = [min(P['xr'].min(), P['xf'].min()), max(P['xr'].max(), P['xf'].max())]
    pad = 0.04*(lim[1]-lim[0]); lim = [lim[0]-pad, lim[1]+pad]
    ax.plot(lim, lim, ls='--', c='0.45', lw=.8)
    ax.set_xlim(lim); ax.set_ylim(lim)
    ax.set_xlabel(r'$\log_2$FC  R limma-voom')
    ax.set_ylabel(r'$\log_2$FC  federated' if i%ncol == 0 else '')
    ax.set_title(P['label'], loc='left', fontweight='bold')
    txt = f"$r$ = {P['r']:.4f}\n$n$ = {P['n']:,}"
    if 'jac' in P: txt += f"\n$F_1$ = {P['f1']:.4f}"
    ax.text(.04,.96, txt, transform=ax.transAxes, va='top', fontsize=8,
            bbox=dict(fc='white', ec='0.8', alpha=.9, pad=3))

# ---- summary row ----
sub = fig.add_subplot(gs[nrow, :])
labels = [P['label'] for P in pairs]
x = np.arange(K)
has_deg = all('jac' in P for P in pairs)
w = 0.26 if has_deg else 0.45
sub.bar(x - (w if has_deg else 0), [P['r'] for P in pairs], width=w,
        color='#2c6fbb', label='Pearson $r$')
if has_deg:
    sub.bar(x,     [P['jac'] for P in pairs], width=w, color='#7a9a5b', label='Jaccard')
    sub.bar(x + w, [P['f1']  for P in pairs], width=w, color='#d98b3a', label='$F_1$')
lo = min([P['r'] for P in pairs] + ([P['jac'] for P in pairs] if has_deg else []))
sub.set_ylim(max(0, lo - 0.02), 1.004)
sub.set_xticks(x); sub.set_xticklabels(labels, fontsize=8.5, rotation=12, ha='right')
sub.set_ylabel('agreement with R limma-voom')
sub.set_title('Summary across contrasts', loc='left', fontweight='bold')
sub.legend(frameon=False, fontsize=8.5, ncol=3, loc='lower right')
sub.grid(axis='y', alpha=.25, lw=.5)
for i, P in enumerate(pairs):
    sub.text(i - (w if has_deg else 0), P['r'] + 0.0012, f"{P['r']:.4f}",
             ha='center', fontsize=7.5, rotation=90, va='bottom')

if a.title:
    fig.suptitle(a.title, fontweight='bold', x=0.06, ha='left', y=0.995)
fig.savefig(a.out); fig.savefig(a.out.rsplit('.',1)[0] + '.pdf')
print(f"[saved] {a.out}")
for P in pairs:
    line = f"  {P['label']:<32} n={P['n']:>7,}  r={P['r']:.6f}  rho={P['rho']:.6f}"
    if 'jac' in P:
        line += f"  Jaccard={P['jac']:.4f}  F1={P['f1']:.4f}  DEG R/fed={P['nr']:,}/{P['nf']:,}"
    print(line)
