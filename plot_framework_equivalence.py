#!/usr/bin/env python3
"""
Framework equivalence panel: the same core wrapped in different orchestrations.

Usage (2 or 3 frameworks):
  python plot_framework_equivalence.py \
      --ref  "Standalone|standalone.csv" \
      --cmp  "Flower|flower.csv" \
      --cmp  "fedlang-py|fedlang.csv" \
      --title "Bottomly" --out framework.png
The first --ref is the reference; every --cmp is compared against it.
"""
import argparse, numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from scipy.stats import pearsonr, spearmanr

plt.rcParams.update({"font.family":"serif","font.size":9,"axes.titlesize":10,
  "savefig.dpi":300,"savefig.bbox":"tight","axes.spines.top":False,"axes.spines.right":False})

ap = argparse.ArgumentParser()
ap.add_argument('--ref', required=True, help='"Name|file.csv" reference framework')
ap.add_argument('--cmp', action='append', required=True, help='"Name|file.csv", repeatable')
ap.add_argument('--title', default=''); ap.add_argument('--out', default='framework.png')
ap.add_argument('--alpha', type=float, default=0.05); ap.add_argument('--lfc', type=float, default=1.0)
a = ap.parse_args()

def pick(cols, names):
    low = {c.lower(): c for c in cols}
    for n in names:
        if n.lower() in low: return low[n.lower()]
def load(spec):
    name, path = spec.split('|', 1)
    d = pd.read_csv(path.strip())
    g = pick(d.columns, ['gene','gene_id','Gene'])
    l = pick(d.columns, ['logFC','log2FoldChange'])
    q = pick(d.columns, ['adj.P.Val','padj','FDR'])
    v = pick(d.columns, ['P.Value','pvalue'])
    d = d.rename(columns={g:'gene', l:'lfc', q:'adjp', v:'p'})
    d['gene'] = d['gene'].astype(str)
    return name.strip(), d[['gene','lfc','adjp','p']]

rname, R = load(a.ref)
others = [load(s) for s in a.cmp]
K = len(others)
eps = np.finfo(np.float64).eps

fig, ax = plt.subplots(2, K+1, figsize=(4.6*(K+1), 7.0))
if K+1 == 1: ax = ax.reshape(2,1)

rows = []
for k, (name, D) in enumerate(others):
    m = R.merge(D, on='gene', suffixes=('_r','_o'))
    xr, xo = m['lfc_r'].to_numpy(), m['lfc_o'].to_numpy()
    d = np.abs(xr - xo)
    pr = pearsonr(xr, xo)[0]; sp = spearmanr(xr, xo)[0]
    sr = set(m.loc[(m['adjp_r'] < a.alpha), 'gene'])
    so = set(m.loc[(m['adjp_o'] < a.alpha), 'gene'])
    jac = len(sr & so)/max(len(sr | so), 1)
    rows.append(dict(name=name, n=len(m), maxd=d.max(), med=np.median(d),
                     zero=(d==0).sum(), r=pr, rho=sp, jac=jac,
                     nr=len(sr), no=len(so), shared=len(sr & so)))

    # --- top row: |delta| histogram ---
    A = ax[0, k]
    nz = d[d > 0]
    if len(nz):
        A.hist(np.log10(nz), bins=40, color='#4a7fb5', edgecolor='white', linewidth=0.4)
        A.axvline(np.log10(eps), ls='--', c='#c0392b', lw=1.2, label='float64 $\\epsilon$')
        A.legend(frameon=False, fontsize=8)
    else:
        A.text(.5,.5, 'all differences\nexactly zero', ha='center', va='center',
               transform=A.transAxes, fontsize=11, fontweight='bold', color='#2c6fbb')
        A.set_xticks([]); A.set_yticks([])
    A.set_xlabel(r'$\log_{10}|\Delta\log_2$FC$|$')
    A.set_ylabel('number of genes' if k == 0 else '')
    A.set_title(f'{name} vs {rname}', loc='left', fontweight='bold')
    A.text(.03,.97, f'max $|\\Delta|$ = {d.max():.2e}\n{(d==0).sum():,} / {len(d):,} exactly zero',
           transform=A.transAxes, va='top', fontsize=8,
           bbox=dict(fc='white',ec='0.8',alpha=.9,pad=3))

    # --- bottom row: scatter ---
    B = ax[1, k]
    B.scatter(xr, xo, s=2, c='#4a7fb5', alpha=.3, rasterized=True)
    lim = [min(xr.min(), xo.min()), max(xr.max(), xo.max())]
    B.plot(lim, lim, ls='--', c='0.4', lw=.8); B.set_xlim(lim); B.set_ylim(lim)
    B.set_xlabel(rf'$\log_2$FC  {rname}'); B.set_ylabel(rf'$\log_2$FC  {name}' if k==0 else '')
    B.text(.04,.96, f'$r$ = {pr:.10f}\nJaccard = {jac:.4f}', transform=B.transAxes,
           va='top', fontsize=8, bbox=dict(fc='white',ec='0.8',alpha=.9,pad=3))

# --- last column: summary table ---
for row in (0,1):
    ax[row, K].axis('off')
tab = ax[0, K]
lines = [f'{"":<14}{"max |Δ|":>10}{"r":>13}{"Jaccard":>10}', '─'*47]
for r_ in rows:
    lines.append(f'{r_["name"][:13]:<14}{r_["maxd"]:>10.1e}{r_["r"]:>13.8f}{r_["jac"]:>10.4f}')
lines.append('')
lines.append(f'{"":<14}{"DEGs":>10}{"shared":>13}')
lines.append(f'{rname[:13]:<14}{rows[0]["nr"]:>10,}')
for r_ in rows:
    lines.append(f'{r_["name"][:13]:<14}{r_["no"]:>10,}{r_["shared"]:>13,}')
tab.text(0.0, 0.95, '\n'.join(lines), transform=tab.transAxes, va='top',
         family='monospace', fontsize=8.5)
tab.set_title('Summary', loc='left', fontweight='bold')

note = ax[1, K]
note.text(0.0, 0.92,
  'The same numerical core,\nwrapped in different\norchestration layers.\n\n'
  'Differences at this scale are\nfloating-point rounding from\nserialisation, not from the\nmathematics.',
  transform=note.transAxes, va='top', fontsize=9.5)

if a.title: fig.suptitle(a.title, fontweight='bold', x=0.06, ha='left', y=0.98)
fig.tight_layout(rect=[0,0,1,0.96])
fig.savefig(a.out); fig.savefig(a.out.rsplit('.',1)[0]+'.pdf')
print(f"[saved] {a.out}")
for r_ in rows:
    print(f"  {r_['name']:<14} n={r_['n']:,}  max|d|={r_['maxd']:.3e}  r={r_['r']:.10f}  Jaccard={r_['jac']:.4f}")
