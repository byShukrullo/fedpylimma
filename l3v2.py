import sys, argparse
import numpy as np, pandas as pd
from scipy.stats import pearsonr, spearmanr

def pick(cols, cands):
    low = {c.lower(): c for c in cols}
    for c in cands:
        if c.lower() in low: return low[c.lower()]
    return None

ap = argparse.ArgumentParser()
ap.add_argument('r_csv'); ap.add_argument('py_csv')
ap.add_argument('--name', default='dataset'); ap.add_argument('--n', default='?')
ap.add_argument('--alpha', type=float, default=0.05)
ap.add_argument('--min-aveexpr', type=float, default=None)
a = ap.parse_args()

R = pd.read_csv(a.r_csv); P = pd.read_csv(a.py_csv)
print("R ustunlari :", list(R.columns))
print("py ustunlari:", list(P.columns))

def gene_col(df):
    for c in ['gene','Gene','gene_id','GeneID','genes','Geneid','symbol']:
        if c in df.columns: return c
    return df.columns[0]

gR, gP = gene_col(R), gene_col(P)
lfcR = pick(R.columns, ['logFC','log2FoldChange','log2FC','lfc'])
lfcP = pick(P.columns, ['logFC','log2FoldChange','log2FC','lfc'])
apR  = pick(R.columns, ['adj.P.Val','padj','FDR','adj_p','qvalue'])
apP  = pick(P.columns, ['adj.P.Val','padj','FDR','adj_p','qvalue'])
pRc  = pick(R.columns, ['P.Value','pvalue','PValue','p_value'])
pPc  = pick(P.columns, ['P.Value','pvalue','PValue','p_value'])
aeR  = pick(R.columns, ['AveExpr','aveexpr','logCPM'])

R = R.rename(columns={gR:'gene', lfcR:'lfc', apR:'adjp'})
P = P.rename(columns={gP:'gene', lfcP:'lfc', apP:'adjp'})
R['gene'] = R['gene'].astype(str); P['gene'] = P['gene'].astype(str)
Rcols = ['gene','lfc','adjp'] + ([pRc] if pRc else []) + ([aeR] if aeR else [])
Rcols = list(dict.fromkeys([c for c in Rcols if c in R.columns]))
Pcols = ['gene','lfc','adjp'] + ([pPc] if pPc else [])
Pcols = list(dict.fromkeys([c for c in Pcols if c in P.columns]))
m = R[Rcols].merge(P[Pcols], on='gene', suffixes=('_R','_py'))
print("mos kelgan genlar:", len(m))

if a.min_aveexpr is not None and aeR and aeR in m.columns:
    before = len(m); m = m[m[aeR] > a.min_aveexpr]
    print(f"AveExpr>{a.min_aveexpr} dan keyin: {len(m)} (before {before})")

r_lfc,_ = pearsonr(m['lfc_R'], m['lfc_py'])
if pRc and pPc:
    rho,_ = spearmanr(m[pRc+'_R' if pRc==pPc else pRc], m[pPc+'_py' if pRc==pPc else pPc])
else:
    rho,_ = spearmanr(m['adjp_R'], m['adjp_py'])
degR = set(m.loc[m['adjp_R']<a.alpha,'gene']); degP = set(m.loc[m['adjp_py']<a.alpha,'gene'])
i = len(degR & degP); u = len(degR | degP)
jacc = i/u if u else 0
prec = i/len(degP) if degP else 0; rec = i/len(degR) if degR else 0
f1 = 2*prec*rec/(prec+rec) if (prec+rec) else 0
print("="*50)
print(f"{a.name}  n={a.n}  r={r_lfc:.4f}  rho={rho:.4f}  Jaccard={jacc:.4f}  F1={f1:.4f}")
print(f"DEGs: R={len(degR)} py={len(degP)} shared={i}")
print("="*50)
