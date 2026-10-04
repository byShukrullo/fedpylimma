import argparse, numpy as np, pandas as pd
ap = argparse.ArgumentParser()
ap.add_argument('--counts', required=True); ap.add_argument('--meta', required=True)
ap.add_argument('--group-col', required=True)
ap.add_argument('--cpm-threshold', type=float, default=1.0)
ap.add_argument('--out-counts', required=True); ap.add_argument('--out-genes', required=True)
a = ap.parse_args()
counts = pd.read_csv(a.counts, sep='\t', index_col=0)
meta = pd.read_csv(a.meta, sep='\t', index_col=0)
common = [s for s in counts.columns if s in meta.index]
counts = counts[common]; group = meta.loc[common, a.group_col].astype(str).values
labels, cnts = np.unique(group, return_counts=True)
print("groups:", dict(zip(labels, cnts.tolist())))
lib = counts.sum(axis=0).values.astype(float)
cpm = counts.values / lib * 1e6
min_grp = int(cnts.min())
keep = (cpm >= a.cpm_threshold).sum(axis=1) >= min_grp
print(f"CPM>={a.cpm_threshold} in at least {min_grp} samples -> kept {int(keep.sum())} / {len(keep)} genes")
cf = counts.loc[keep]
cf.to_csv(a.out_counts, sep='\t')
pd.Series(cf.index).to_csv(a.out_genes, index=False, header=False)
print("saved:", a.out_counts, cf.shape)
