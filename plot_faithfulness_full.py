#!/usr/bin/env python3
"""
Faithfulness panel: this implementation versus R limma-voom.
Six panels: logFC scatter, significance scatter, Bland-Altman, p-value histograms,
side-by-side volcanoes, top-K overlap.

Usage:
  python plot_faithfulness_full.py --r R_limma.csv --py fed.csv \
      --title "Bottomly, CPM filter" --out faithfulness.png
"""
import argparse, numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from scipy.stats import pearsonr, spearmanr

plt.rcParams.update({"font.family":"serif","font.size":9,"axes.titlesize":10,
  "savefig.dpi":300,"savefig.bbox":"tight","axes.spines.top":False,"axes.spines.right":False})

ap = argparse.ArgumentParser()
ap.add_argument('--r', required=True, help='R limma-voom results CSV')
ap.add_argument('--py', required=True, help='this implementation CSV')
ap.add_argument('--title', default=''); ap.add_argument('--out', default='faithfulness.png')
ap.add_argument('--alpha', type=float, default=0.05); ap.add_argument('--lfc', type=float, default=1.0)
a = ap.parse_args()

def pick(cols, names):
    low = {c.lower(): c for c in cols}
    for n in names:
        if n.lower() in low: return low[n.lower()]
def load(p):
    d = pd.read_csv(p)
    g = pick(d.columns, ['gene','gene_id','Gene','GeneID'])
    l = pick(d.columns, ['logFC','log2FoldChange'])
    q = pick(d.columns, ['adj.P.Val','padj','FDR'])
    v = pick(d.columns, ['P.Value','pvalue'])
    d = d.rename(columns={g:'gene', l:'lfc', q:'adjp', v:'p'})
    d['gene'] = d['gene'].astype(str)
    return d[['gene','lfc','adjp','p']]

R, PY = load(a.r), load(a.py)
m = R.merge(PY, on='gene', suffixes=('_r','_py'))
n = len(m)
xr, xp = m['lfc_r'].to_numpy(), m['lfc_py'].to_numpy()
pr = pearsonr(xr, xp)[0]; sr = spearmanr(xr, xp)[0]
diff = xp - xr; avg = (xp + xr) / 2

fig = plt.figure(figsize=(14.5, 7.2))
gs = fig.add_gridspec(2, 3, hspace=0.42, wspace=0.30)

# ---- 1. logFC scatter ----
ax = fig.add_subplot(gs[0,0])
ax.scatter(xr, xp, s=2, c='#4a7fb5', alpha=.3, rasterized=True)
lim = [min(xr.min(), xp.min()), max(xr.max(), xp.max())]
ax.plot(lim, lim, ls='--', c='0.4', lw=.8)
ax.set_xlim(lim); ax.set_ylim(lim)
ax.set_xlabel(r'$\log_2$FC  R limma-voom'); ax.set_ylabel(r'$\log_2$FC  this work')
ax.set_title('(a) Fold changes', loc='left', fontweight='bold')
ax.text(.04,.96, f'$r$ = {pr:.6f}\n$\\rho$ = {sr:.6f}\n$n$ = {n:,}', transform=ax.transAxes,
        va='top', fontsize=8, bbox=dict(fc='white',ec='0.8',alpha=.9,pad=3))

# ---- 2. significance scatter ----
ax = fig.add_subplot(gs[0,1])
yr = -np.log10(m['p_r'].clip(lower=1e-300)); yp = -np.log10(m['p_py'].clip(lower=1e-300))
ax.scatter(yr, yp, s=2, c='#d98b3a', alpha=.3, rasterized=True)
l2 = [0, max(yr.quantile(.9995), yp.quantile(.9995))]
ax.plot(l2, l2, ls='--', c='0.4', lw=.8); ax.set_xlim(l2); ax.set_ylim(l2)
ax.set_xlabel(r'$-\log_{10}P$  R'); ax.set_ylabel(r'$-\log_{10}P$  this work')
ax.set_title('(b) Significance ranking', loc='left', fontweight='bold')
ax.text(.04,.96, f'$\\rho$ = {spearmanr(yr, yp)[0]:.6f}', transform=ax.transAxes,
        va='top', fontsize=8, bbox=dict(fc='white',ec='0.8',alpha=.9,pad=3))

# ---- 3. Bland-Altman ----
ax = fig.add_subplot(gs[0,2])
ax.scatter(avg, diff, s=2, c='#7a9a5b', alpha=.3, rasterized=True)
md, sd = diff.mean(), diff.std()
ax.axhline(md, c='#c0392b', lw=1); ax.axhline(md+1.96*sd, ls='--', c='#c0392b', lw=.8)
ax.axhline(md-1.96*sd, ls='--', c='#c0392b', lw=.8)
ax.set_xlabel(r'mean $\log_2$FC'); ax.set_ylabel(r'this work $-$ R')
ax.set_title('(c) Bland--Altman', loc='left', fontweight='bold')
ax.text(.04,.96, f'bias = {md:+.2e}\n95% LoA $\\pm${1.96*sd:.2e}', transform=ax.transAxes,
        va='top', fontsize=8, bbox=dict(fc='white',ec='0.8',alpha=.9,pad=3))

# ---- 4+5. volcanoes ----
xmax = max(np.abs(xr).max(), np.abs(xp).max())*1.02
ymax = max((-np.log10(m['adjp_r'].clip(lower=1e-300))).quantile(.999),
           (-np.log10(m['adjp_py'].clip(lower=1e-300))).quantile(.999))*1.05
sets = []
for k,(suf,name) in enumerate([('_r','(d) R limma-voom'), ('_py','(e) This work')]):
    A = fig.add_subplot(gs[1,k])
    x = m['lfc'+suf]; y = -np.log10(m['adjp'+suf].clip(lower=1e-300))
    sig = (m['adjp'+suf] < a.alpha) & (x.abs() >= a.lfc)
    up, dn = sig & (x>0), sig & (x<0)
    sets.append(set(m.loc[sig,'gene']))
    A.scatter(x[~sig], y[~sig], s=2, c='#bbbbbb', alpha=.4, rasterized=True)
    A.scatter(x[up], y[up], s=3, c='#c0392b', alpha=.6, rasterized=True)
    A.scatter(x[dn], y[dn], s=3, c='#2c6fbb', alpha=.6, rasterized=True)
    A.axhline(-np.log10(a.alpha), ls='--', lw=.7, c='k')
    A.axvline(a.lfc, ls='--', lw=.7, c='k'); A.axvline(-a.lfc, ls='--', lw=.7, c='k')
    A.set_xlim(-xmax,xmax); A.set_ylim(0,ymax)
    A.set_xlabel(r'$\log_2$ fold change'); A.set_ylabel(r'$-\log_{10}$ adj. $p$' if k==0 else '')
    A.set_title(name, loc='left', fontweight='bold')
    A.text(.03,.97, f'up {int(up.sum()):,} | down {int(dn.sum()):,}', transform=A.transAxes,
           va='top', fontsize=8, bbox=dict(fc='white',ec='0.8',alpha=.9,pad=2))

# ---- 6. top-K overlap ----
ax = fig.add_subplot(gs[1,2])
r_rank  = m.sort_values('p_r')['gene'].tolist()
py_rank = m.sort_values('p_py')['gene'].tolist()
Ks = [10,25,50,100,200,500,1000,2000,5000]
Ks = [k for k in Ks if k <= n]
ov = [len(set(r_rank[:k]) & set(py_rank[:k]))/k for k in Ks]
ax.plot(Ks, ov, 'o-', c='#4a7fb5', ms=4, lw=1.3)
ax.set_xscale('log'); ax.set_ylim(min(0.85, min(ov)-0.02), 1.005)
ax.set_xlabel('top $K$ genes by $p$-value'); ax.set_ylabel('overlap fraction')
ax.set_title('(f) Top-$K$ agreement', loc='left', fontweight='bold')
ax.grid(alpha=.25, lw=.5)
# DEG set metrics
sr_, sp_ = sets[0], sets[1]
inter, union = len(sr_&sp_), len(sr_|sp_)
jac = inter/max(union,1); f1 = 2*inter/max(len(sr_)+len(sp_),1)
ax.text(.04,.14, f'Jaccard = {jac:.4f}\n$F_1$ = {f1:.4f}', transform=ax.transAxes,
        fontsize=8.5, bbox=dict(fc='white',ec='0.8',alpha=.9,pad=3))

if a.title: fig.suptitle(a.title, fontweight='bold', x=0.075, ha='left', y=0.97)
fig.savefig(a.out); fig.savefig(a.out.rsplit('.',1)[0]+'.pdf')
print(f"[saved] {a.out}")
print(f"  n={n:,}  r={pr:.6f}  rho={sr:.6f}  Jaccard={jac:.4f}  F1={f1:.4f}")
