#!/usr/bin/env python3
"""
Yonma-yon volcano plotlar: bir xil o'qlar, bir xil chegaralar, ostida DEG statistikasi.
Usage:
  python plot_volcano_compare.py --out fig.png --title "Bottomly" \
      --panel "fedpylimma|fed.csv" --panel "R limma|R.csv" --panel "FedPyDESeq2|deseq.csv"
"""
import argparse, os, numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({"font.family":"serif","font.size":9,"axes.titlesize":10,
    "savefig.dpi":300,"savefig.bbox":"tight","axes.spines.top":False,"axes.spines.right":False})

def pick(cols,c):
    low={x.lower():x for x in cols}
    for k in c:
        if k.lower() in low: return low[k.lower()]
def gcol(df):
    for c in ['gene','gene_id','Gene','GeneID','Geneid','symbol']:
        if c in df.columns: return c
    return df.columns[0]
def load(p):
    d=pd.read_csv(p); g=gcol(d)
    l=pick(d.columns,['logFC','log2FoldChange','log2FC']); a=pick(d.columns,['adj.P.Val','padj','FDR','qvalue'])
    d=d.rename(columns={g:'gene',l:'lfc',a:'adjp'}); d['gene']=d['gene'].astype(str)
    return d[['gene','lfc','adjp']].dropna()

ap=argparse.ArgumentParser()
ap.add_argument('--panel',action='append',required=True,help='"Name|file.csv"')
ap.add_argument('--out',default='volcano_compare.png'); ap.add_argument('--title',default='')
ap.add_argument('--alpha',type=float,default=0.05); ap.add_argument('--lfc',type=float,default=1.0)
a=ap.parse_args()
panels=[]
for p in a.panel:
    n,f=p.split('|',1); panels.append((n.strip(),load(os.path.expanduser(f.strip()))))

# restrict to the shared genes, so the comparison is fair
common=set(panels[0][1]['gene'])
for _,d in panels[1:]: common&=set(d['gene'])
panels=[(n,d[d['gene'].isin(common)].set_index('gene').loc[sorted(common)].reset_index()) for n,d in panels]

# bir xil o'qlar
xmax=max(np.abs(d['lfc']).quantile(0.999) for _,d in panels)*1.05
ymax=max((-np.log10(d['adjp'].clip(lower=1e-300))).quantile(0.999) for _,d in panels)*1.05
degs=[set(d.loc[(d['adjp']<a.alpha)&(d['lfc'].abs()>=a.lfc),'gene']) for _,d in panels]

k=len(panels); fig,axes=plt.subplots(1,k,figsize=(3.6*k,3.9),squeeze=False); axes=axes[0]
for i,(n,d) in enumerate(panels):
    ax=axes[i]; y=-np.log10(d['adjp'].clip(lower=1e-300)); x=d['lfc']
    sig=(d['adjp']<a.alpha)&(x.abs()>=a.lfc); up=sig&(x>0); dn=sig&(x<0)
    ax.scatter(x[~sig],y[~sig],s=2,c='#bbbbbb',alpha=.4,rasterized=True)
    ax.scatter(x[up],y[up],s=3,c='#c0392b',alpha=.6,rasterized=True)
    ax.scatter(x[dn],y[dn],s=3,c='#2c6fbb',alpha=.6,rasterized=True)
    ax.axhline(-np.log10(a.alpha),ls='--',lw=.7,c='k'); ax.axvline(a.lfc,ls='--',lw=.7,c='k'); ax.axvline(-a.lfc,ls='--',lw=.7,c='k')
    ax.set_xlim(-xmax,xmax); ax.set_ylim(0,ymax)
    ax.set_xlabel('log$_2$ fold change'); ax.set_ylabel('$-\\log_{10}$ adj. $p$' if i==0 else '')
    ax.set_title(n,fontweight='bold',loc='left')
    txt=f"up {int(up.sum()):,} | down {int(dn.sum()):,}"
    if i>0:
        ref=degs[0]; cur=degs[i]; j=len(ref&cur)/max(len(ref|cur),1)
        txt+=f"\nvs {panels[0][0]}: Jaccard {j:.3f}"
    ax.text(0.02,0.97,txt,transform=ax.transAxes,va='top',fontsize=7.5,bbox=dict(fc='white',ec='.8',alpha=.9,pad=2))
if a.title: fig.suptitle(a.title,fontweight='bold',y=1.02)
fig.tight_layout(); fig.savefig(a.out); print(f"[saved] {a.out}  (genes in common: {len(common):,})")
for i,(n,_) in enumerate(panels): print(f"  {n}: {len(degs[i]):,} DEGs")
