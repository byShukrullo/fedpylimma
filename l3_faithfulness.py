#!/usr/bin/env python3
"""
L3 faithfulness: pylimma (fedlimma) against R limma.
Compares two result CSVs and prints the numbers for the thesis table.

Usage:
  python l3_faithfulness.py R_baseline.csv pylimma_output.csv --name Bottomly --n 21

Column names are detected automatically. If detection fails, the available
columns are printed so the mapping can be adjusted.
"""
import sys, argparse
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

def pick(cols, candidates):
    low = {c.lower(): c for c in cols}
    for cand in candidates:
        if cand.lower() in low:
            return low[cand.lower()]
    return None

def load(path):
    # the first column may be the gene ID (index_col=0) or a separate column
    df = pd.read_csv(path)
    return df

def find_gene_col(df):
    for c in ['gene','Gene','gene_id','GeneID','genes','Geneid','ENSEMBL','symbol','Symbol']:
        if c in df.columns:
            return c
    # otherwise the first column, which is often an unnamed index
    return df.columns[0]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('r_csv'); ap.add_argument('py_csv')
    ap.add_argument('--name', default='dataset'); ap.add_argument('--n', default='?')
    ap.add_argument('--alpha', type=float, default=0.05)
    a = ap.parse_args()

    R = load(a.r_csv); P = load(a.py_csv)
    print(f"[{a.name}] R ustunlari:  {list(R.columns)}")
    print(f"[{a.name}] py ustunlari: {list(P.columns)}")

    gR = find_gene_col(R); gP = find_gene_col(P)
    lfcR = pick(R.columns, ['logFC','log2FC','log2FoldChange','lfc'])
    lfcP = pick(P.columns, ['logFC','log2FC','log2FoldChange','lfc'])
    apR  = pick(R.columns, ['adj.P.Val','padj','adj_p','FDR','qvalue','adj.P.Value','adj.P'])
    apP  = pick(P.columns, ['adj.P.Val','padj','adj_p','FDR','qvalue','adj.P.Value','adj.P'])
    pR   = pick(R.columns, ['P.Value','pvalue','p_value','PValue','p'])
    pP   = pick(P.columns, ['P.Value','pvalue','p_value','PValue','p'])

    miss = [n for n,v in [('R logFC',lfcR),('py logFC',lfcP),('R adjP',apR),('py adjP',apP)] if v is None]
    if miss:
        print("\n!! Topolmadim:", miss)
        print("   Ustun nomlarini menga ayting, skriptni moslayman.")
        sys.exit(1)

    R = R.rename(columns={gR:'gene'}); P = P.rename(columns={gP:'gene'})
    R['gene'] = R['gene'].astype(str); P['gene'] = P['gene'].astype(str)
    m = R[['gene',lfcR,apR] + ([pR] if pR else [])].merge(
        P[['gene',lfcP,apP] + ([pP] if pP else [])], on='gene', suffixes=('_R','_py'))
    print(f"[{a.name}] mos kelgan genlar: {len(m)}  (R={len(R)}, py={len(P)})")
    if len(m) < 10:
        print("!! Very few genes matched; the gene ID formats may differ.")
        sys.exit(1)

    # logFC column names carry a suffix
    lfcR2 = lfcR+'_R' if lfcR==lfcP else lfcR
    lfcP2 = lfcP+'_py' if lfcR==lfcP else lfcP
    apR2  = apR+'_R' if apR==apP else apR
    apP2  = apP+'_py' if apR==apP else apP

    r_lfc,_  = pearsonr(m[lfcR2], m[lfcP2])
    # Spearman on the p-value rank when a p column exists, otherwise on adj.P
    if pR and pP:
        pR2 = pR+'_R' if pR==pP else pR; pP2 = pP+'_py' if pR==pP else pP
        rho,_ = spearmanr(m[pR2], m[pP2])
    else:
        rho,_ = spearmanr(m[apR2], m[apP2])

    degR = set(m.loc[m[apR2] < a.alpha, 'gene'])
    degP = set(m.loc[m[apP2] < a.alpha, 'gene'])
    inter = len(degR & degP); union = len(degR | degP)
    jacc = inter/union if union else float('nan')
    prec = inter/len(degP) if degP else float('nan')
    rec  = inter/len(degR) if degR else float('nan')
    f1 = 2*prec*rec/(prec+rec) if (prec+rec) else float('nan')

    print("\n" + "="*54)
    print(f"  {a.name}  (n={a.n})")
    print("="*54)
    print(f"  Pearson r  (logFC)   = {r_lfc:.4f}")
    print(f"  Spearman rho         = {rho:.4f}")
    print(f"  Jaccard    (DEG)     = {jacc:.4f}")
    print(f"  F1         (DEG)     = {f1:.4f}")
    print(f"  DEGs: R={len(degR)}  py={len(degP)}  shared={inter}")
    print("\n  For the thesis (copy these):")
    print(f"  {a.name}  n={a.n}  r={r_lfc:.4f}  rho={rho:.4f}  Jaccard={jacc:.4f}  F1={f1:.4f}")
    print("="*54)

if __name__ == '__main__':
    main()
