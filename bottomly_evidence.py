import sys, numpy as np, pandas as pd

def pick(cols, cands):
    low={c.lower():c for c in cols}
    for c in cands:
        if c.lower() in low: return low[c.lower()]
def gcol(df):
    for c in ['gene','gene_id','Gene','GeneID','Geneid']:
        if c in df.columns: return c
    return df.columns[0]

R = pd.read_csv(sys.argv[1]); P = pd.read_csv(sys.argv[2])
R = R.rename(columns={gcol(R):'gene', pick(R.columns,['adj.P.Val','padj','FDR']):'adjp',
                      pick(R.columns,['logFC','log2FoldChange']):'lfc'})
P = P.rename(columns={gcol(P):'gene', pick(P.columns,['adj.P.Val','padj','FDR']):'adjp',
                      pick(P.columns,['logFC','log2FoldChange']):'lfc'})
R['gene']=R['gene'].astype(str); P['gene']=P['gene'].astype(str)
m = R[['gene','adjp','lfc']].merge(P[['gene','adjp','lfc']], on='gene', suffixes=('_R','_py')).dropna()

degR = m['adjp_R']<0.05; degP = m['adjp_py']<0.05
disagree = m[degR != degP]
print(f"Jami gen: {len(m):,}")
print(f"R DEG: {degR.sum():,} | py DEG: {degP.sum():,} | mos kelmagan: {len(disagree):,}")
print()
for lo, hi, lbl in [(0.04,0.06,'0.04-0.06'),(0.03,0.07,'0.03-0.07'),(0.02,0.10,'0.02-0.10')]:
    near = disagree[((disagree['adjp_R']>lo)&(disagree['adjp_R']<hi)) |
                    ((disagree['adjp_py']>lo)&(disagree['adjp_py']<hi))]
    print(f"  mos kelmaganlardan {lbl} oraligida: {len(near):,} ({100*len(near)/max(len(disagree),1):.1f}%)")
print()
print(f"  max |delta adj.P| (mos kelmaganlar): {np.abs(disagree['adjp_R']-disagree['adjp_py']).max():.2e}")
print(f"  max |delta logFC| (mos kelmaganlar): {np.abs(disagree['lfc_R']-disagree['lfc_py']).max():.4f}")
print(f"  median adj.P (R, mos kelmaganlar): {disagree['adjp_R'].median():.4f}")
allnear = m[((m['adjp_R']>0.04)&(m['adjp_R']<0.06))]
print(f"\n  Kontekst: butun datasetda 0.04<adj.P<0.06: {len(allnear):,} gen")
