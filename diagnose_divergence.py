"""
diagnose_divergence.py
=======================
Compare R baseline vs Python FedLimma side-by-side for the top genes
to identify the root cause of P-value ranking divergence despite
near-perfect log2FC agreement.
"""
import sys
import numpy as np
import pandas as pd

R_BASELINE = sys.argv[1] if len(sys.argv) > 1 else \
    "/Users/shukrullofoziljonov/federated-dea-comparison/results/limma_UQ_centralized_results.csv"
FED = sys.argv[2] if len(sys.argv) > 2 else \
    "/Users/shukrullofoziljonov/federated-dea-comparison/results/bottomly_fedlimma_vs_UQbaseline.csv"

print(f"R baseline:    {R_BASELINE}")
print(f"Python FedLimma: {FED}")

r = pd.read_csv(R_BASELINE)
f = pd.read_csv(FED)

# Standardize R columns
r = r.rename(columns={
    "log2FoldChange": "logFC",
    "pvalue":         "P.Value",
    "padj":           "adj.P.Val",
    "gene_id":        "gene",
})

# Merge
m = r[["gene", "logFC", "AveExpr", "t", "P.Value", "adj.P.Val"]].merge(
    f[["gene", "logFC", "t", "P.Value", "adj.P.Val"]],
    on="gene", suffixes=("_R", "_py")
)
print(f"\nMerged: {len(m)} genes")

# === Top 20 by R baseline P-value ===
print("\n" + "=" * 100)
print(" TOP 20 by R baseline (smallest P.Value) — side by side")
print("=" * 100)
top_r = m.nsmallest(20, "P.Value_R")[
    ["gene", "logFC_R", "logFC_py", "t_R", "t_py",
     "P.Value_R", "P.Value_py", "adj.P.Val_R", "adj.P.Val_py"]
].copy()

# format for readability
for c in ["logFC_R", "logFC_py", "t_R", "t_py"]:
    top_r[c] = top_r[c].map(lambda x: f"{x:7.3f}")
for c in ["P.Value_R", "P.Value_py", "adj.P.Val_R", "adj.P.Val_py"]:
    top_r[c] = top_r[c].map(lambda x: f"{x:.2e}")
print(top_r.to_string(index=False))

print("\n" + "=" * 100)
print(" TOP 20 by Python FedLimma (smallest P.Value) — side by side")
print("=" * 100)
top_py = m.nsmallest(20, "P.Value_py")[
    ["gene", "logFC_R", "logFC_py", "t_R", "t_py",
     "P.Value_R", "P.Value_py", "adj.P.Val_R", "adj.P.Val_py"]
].copy()

for c in ["logFC_R", "logFC_py", "t_R", "t_py"]:
    top_py[c] = top_py[c].map(lambda x: f"{x:7.3f}")
for c in ["P.Value_R", "P.Value_py", "adj.P.Val_R", "adj.P.Val_py"]:
    top_py[c] = top_py[c].map(lambda x: f"{x:.2e}")
print(top_py.to_string(index=False))

# === aggregate stats on t and AveExpr ===
print("\n" + "=" * 60)
print(" Aggregate diagnostics")
print("=" * 60)

# t-statistic relationship
r_t_mean = m["t_R"].mean()
py_t_mean = m["t_py"].mean()
r_t_std  = m["t_R"].std()
py_t_std = m["t_py"].std()
print(f"\n  |t_R|   median = {m['t_R'].abs().median():.3f}   "
      f"95%-quantile = {m['t_R'].abs().quantile(0.95):.3f}")
print(f"  |t_py|  median = {m['t_py'].abs().median():.3f}   "
      f"95%-quantile = {m['t_py'].abs().quantile(0.95):.3f}")
print(f"  ratio of |t_py| / |t_R|  median  = "
      f"{(m['t_py'].abs() / m['t_R'].abs()).median():.4f}")
print(f"  Pearson(t_R, t_py)              = "
      f"{np.corrcoef(m['t_R'], m['t_py'])[0,1]:.6f}")

# Look at top 50 R DEGs — where does Py rank them?
top50_R = set(m.nsmallest(50, "P.Value_R")["gene"])
m_sorted_py = m.sort_values("P.Value_py").reset_index(drop=True)
ranks_in_py = m_sorted_py.index[m_sorted_py["gene"].isin(top50_R)].tolist()
print(f"\n  R top-50 DEGs — where does Python rank them?")
print(f"    median rank in Python: {int(np.median(ranks_in_py))}")
print(f"    max rank   in Python:  {int(np.max(ranks_in_py))}")
print(f"    rank distribution: {np.percentile(ranks_in_py, [25, 50, 75, 95]).astype(int).tolist()}")

# And the reverse
top50_py = set(m.nsmallest(50, "P.Value_py")["gene"])
m_sorted_R = m.sort_values("P.Value_R").reset_index(drop=True)
ranks_in_R = m_sorted_R.index[m_sorted_R["gene"].isin(top50_py)].tolist()
print(f"\n  Python top-50 DEGs — where does R rank them?")
print(f"    median rank in R:      {int(np.median(ranks_in_R))}")
print(f"    max rank   in R:       {int(np.max(ranks_in_R))}")
print(f"    rank distribution: {np.percentile(ranks_in_R, [25, 50, 75, 95]).astype(int).tolist()}")

# Find a specific gene to understand: high logFC, high t in one but not other
print("\n" + "=" * 60)
print(" Genes with biggest disagreement in t-statistic")
print("=" * 60)
m["t_diff"] = (m["t_R"].abs() - m["t_py"].abs()).abs()
worst = m.nlargest(10, "t_diff")[
    ["gene", "logFC_R", "logFC_py", "AveExpr", "t_R", "t_py",
     "P.Value_R", "P.Value_py"]
].copy()
for c in ["logFC_R", "logFC_py", "AveExpr", "t_R", "t_py"]:
    worst[c] = worst[c].map(lambda x: f"{x:7.3f}")
for c in ["P.Value_R", "P.Value_py"]:
    worst[c] = worst[c].map(lambda x: f"{x:.2e}")
print(worst.to_string(index=False))
