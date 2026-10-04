#!/usr/bin/env python3
"""
Exactness panel: pooled vs federated, same code, same input.
Usage:
  python plot_exactness_full.py --pooled pooled.csv --fed fed.csv \
      --title "Bottomly (CPM filter)" --out exactness.png
"""
import argparse, numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt

plt.rcParams.update({"font.family":"serif","font.size":9.5,"axes.titlesize":10.5,
  "savefig.dpi":300,"savefig.bbox":"tight","axes.spines.top":False,"axes.spines.right":False})

ap = argparse.ArgumentParser()
ap.add_argument('--pooled', required=True); ap.add_argument('--fed', required=True)
ap.add_argument('--title', default=''); ap.add_argument('--out', default='exactness.png')
ap.add_argument('--alpha', type=float, default=0.05); ap.add_argument('--lfc', type=float, default=1.0)
a = ap.parse_args()

def pick(cols, names):
    low = {c.lower(): c for c in cols}
    for n in names:
        if n.lower() in low: return low[n.lower()]
def load(p):
    d = pd.read_csv(p)
    g = pick(d.columns, ['gene','gene_id','Gene'])
    l = pick(d.columns, ['logFC','log2FoldChange'])
    q = pick(d.columns, ['adj.P.Val','padj','FDR'])
    v = pick(d.columns, ['P.Value','pvalue'])
    d = d.rename(columns={g:'gene', l:'lfc', q:'adjp', v:'p'})
    d['gene'] = d['gene'].astype(str)
    return d[['gene','lfc','adjp','p']]

P, F = load(a.pooled), load(a.fed)
m = P.merge(F, on='gene', suffixes=('_p','_f'))
n = len(m)
d = np.abs(m['lfc_p'].to_numpy() - m['lfc_f'].to_numpy())
eps = np.finfo(np.float64).eps

fig, ax = plt.subplots(1, 4, figsize=(14.2, 3.5))

# ---- 1. histogram of |delta| ----
nz = d[d > 0]
ax[0].hist(np.log10(nz), bins=40, color='#4a7fb5', edgecolor='white', linewidth=0.4)
ax[0].axvline(np.log10(eps), ls='--', c='#c0392b', lw=1.3, label='float64 $\\epsilon$')
ax[0].set_xlabel(r'$\log_{10}|\Delta\log_2$FC$|$  (federated $-$ pooled)')
ax[0].set_ylabel('number of genes')
ax[0].set_title('Per-gene difference', loc='left', fontweight='bold')
ax[0].legend(frameon=False, fontsize=8)
ax[0].text(0.03, 0.97, f'max $|\\Delta|$ = {d.max():.2e}\n$n$ = {n:,} genes\n{(d==0).sum():,} exactly zero',
           transform=ax[0].transAxes, va='top', fontsize=8,
           bbox=dict(fc='white', ec='0.8', alpha=0.9, pad=3))

# ---- 2. scatter logFC ----
ax[1].scatter(m['lfc_p'], m['lfc_f'], s=2, c='#4a7fb5', alpha=0.35, rasterized=True)
lim = [min(m['lfc_p'].min(), m['lfc_f'].min()), max(m['lfc_p'].max(), m['lfc_f'].max())]
ax[1].plot(lim, lim, ls='--', c='0.4', lw=0.8)
ax[1].set_xlim(lim); ax[1].set_ylim(lim)
ax[1].set_xlabel(r'$\log_2$FC  pooled'); ax[1].set_ylabel(r'$\log_2$FC  federated')
ax[1].set_title('Fold changes', loc='left', fontweight='bold')
r = np.corrcoef(m['lfc_p'], m['lfc_f'])[0,1]
ax[1].text(0.04, 0.96, f'$r$ = {r:.10f}', transform=ax[1].transAxes, va='top', fontsize=8,
           bbox=dict(fc='white', ec='0.8', alpha=0.9, pad=3))

# ---- 3+4. volcanoes ----
xmax = max(np.abs(m['lfc_p']).quantile(0.999), np.abs(m['lfc_f']).quantile(0.999)) * 1.05
ymax = max((-np.log10(m['adjp_p'].clip(lower=1e-300))).quantile(0.999),
           (-np.log10(m['adjp_f'].clip(lower=1e-300))).quantile(0.999)) * 1.05
sets = []
for k, (suf, name) in enumerate([('_p','Pooled (1 client)'), ('_f','Federated (3 clients)')]):
    A = ax[2+k]
    x = m['lfc'+suf]; y = -np.log10(m['adjp'+suf].clip(lower=1e-300))
    sig = (m['adjp'+suf] < a.alpha) & (x.abs() >= a.lfc)
    up, dn = sig & (x > 0), sig & (x < 0)
    sets.append(set(m.loc[sig, 'gene']))
    A.scatter(x[~sig], y[~sig], s=2, c='#bbbbbb', alpha=.4, rasterized=True)
    A.scatter(x[up],   y[up],   s=3, c='#c0392b', alpha=.6, rasterized=True)
    A.scatter(x[dn],   y[dn],   s=3, c='#2c6fbb', alpha=.6, rasterized=True)
    A.axhline(-np.log10(a.alpha), ls='--', lw=.7, c='k')
    A.axvline(a.lfc, ls='--', lw=.7, c='k'); A.axvline(-a.lfc, ls='--', lw=.7, c='k')
    A.set_xlim(-xmax, xmax); A.set_ylim(0, ymax)
    A.set_xlabel(r'$\log_2$ fold change')
    A.set_ylabel(r'$-\log_{10}$ adj. $p$' if k == 0 else '')
    A.set_title(name, loc='left', fontweight='bold')
    A.text(0.03, 0.97, f'up {int(up.sum()):,} | down {int(dn.sum()):,}',
           transform=A.transAxes, va='top', fontsize=8,
           bbox=dict(fc='white', ec='0.8', alpha=0.9, pad=2))
jac = len(sets[0] & sets[1]) / max(len(sets[0] | sets[1]), 1)
ax[3].text(0.03, 0.88, f'Jaccard = {jac:.4f}', transform=ax[3].transAxes, va='top',
           fontsize=8.5, color='#c0392b', fontweight='bold')

if a.title: fig.suptitle(a.title, fontweight='bold', x=0.075, ha='left', y=1.04)
fig.tight_layout()
fig.savefig(a.out)
fig.savefig(a.out.rsplit('.',1)[0] + '.pdf')
print(f"[saved] {a.out}")
print(f"  n={n:,}  max|d|={d.max():.3e}  median={np.median(d):.3e}  zero={(d==0).sum():,}")
print(f"  r={r:.10f}  Jaccard(DEG, two-threshold)={jac:.4f}")
