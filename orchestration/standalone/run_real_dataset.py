"""
run_real_dataset.py
====================
Apply FedLimma (federated limma/voom, Stage 1 math core) to a real dataset
and compare against an R-limma baseline CSV.

Handles both common output formats:
  - DESeq2-style:  log2FoldChange, pvalue, padj, gene_id
  - limma-style:   logFC, P.Value, adj.P.Val, (gene index column)

Counts/meta files can be either CSV or TSV (auto-detected by extension).
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from fedlimma_core import FedLimmaClient, run_fedlimma


# ----------------------------------------------------------
# Loaders
# ----------------------------------------------------------
def _detect_sep(path: str) -> str:
    p = Path(path)
    return "\t" if p.suffix in (".tsv", ".txt") else ","


def load_counts(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, sep=_detect_sep(path), index_col=0)
    df = df.round().astype(int)
    return df


def load_metadata(path: str) -> pd.DataFrame:
    """
    Load metadata. Handles:
      (a) standard: first column = sample IDs, other columns = covariates
      (b) duplicated-id format (Bottomly): index column AND a column repeating IDs
    """
    sep = _detect_sep(path)
    df = pd.read_csv(path, sep=sep, index_col=0)
    if len(df.columns):
        c0 = df.columns[0]
        if df[c0].astype(str).tolist() == df.index.astype(str).tolist():
            df = df.drop(columns=[c0])
    return df


def load_baseline(path: str) -> pd.DataFrame:
    """
    Load topTable / DESeq2 results CSV. Detect column naming style.
    Returns DataFrame with columns: gene, logFC, P.Value, adj.P.Val
    """
    df = pd.read_csv(path)

    gene_col = None
    for c in ["gene", "Gene", "gene_id", "ensembl_id", "ID", "id", "symbol"]:
        if c in df.columns:
            gene_col = c
            break
    if gene_col is None:
        if df.columns[0].lower().startswith("unnamed") or df.columns[0] == "":
            gene_col = df.columns[0]

    lfc_col = None
    for c in ["logFC", "log2FoldChange", "log2_fold_change", "log2FC", "lfc"]:
        if c in df.columns:
            lfc_col = c
            break

    pv_col = None
    for c in ["P.Value", "pvalue", "p_value", "PValue", "pval", "P.value"]:
        if c in df.columns:
            pv_col = c
            break

    pa_col = None
    for c in ["adj.P.Val", "padj", "adj_p_value", "FDR", "qvalue"]:
        if c in df.columns:
            pa_col = c
            break

    if not all([gene_col, lfc_col, pv_col, pa_col]):
        raise ValueError(
            f"Could not detect required columns in {path}.\n"
            f"  gene = {gene_col}\n"
            f"  logFC = {lfc_col}\n"
            f"  P.Value = {pv_col}\n"
            f"  adj.P.Val = {pa_col}\n"
            f"Available: {list(df.columns)}"
        )

    out = pd.DataFrame({
        "gene": df[gene_col].astype(str),
        "logFC": df[lfc_col],
        "P.Value": df[pv_col],
        "adj.P.Val": df[pa_col],
    })
    print(f"  detected columns: gene={gene_col!r}, logFC={lfc_col!r}, "
          f"P.Value={pv_col!r}, adj.P.Val={pa_col!r}")
    return out


# ----------------------------------------------------------
# Splitter
# ----------------------------------------------------------
def split_clients(counts, design, group_col_int, n_clients, seed=42):
    rng = np.random.default_rng(seed)
    groups = design[group_col_int].values
    splits = [[] for _ in range(n_clients)]
    for g in np.unique(groups):
        idx = np.where(groups == g)[0]
        rng.shuffle(idx)
        chunks = np.array_split(idx, n_clients)
        for i, ch in enumerate(chunks):
            splits[i].extend(ch.tolist())

    clients = []
    for i, idxs in enumerate(splits):
        idxs = sorted(idxs)
        cnt = counts.iloc[:, idxs]
        dsg = design.iloc[idxs]
        if len(idxs) < 2:
            print(f"WARNING: client {i+1} has only {len(idxs)} samples — skipping")
            continue
        clients.append(FedLimmaClient(cnt, dsg, name=f"site_{i+1}"))
    return clients


# ----------------------------------------------------------
# Comparison metrics
# ----------------------------------------------------------
def compare(fed_df, baseline_df, adj_p_cutoff=0.05,
            top_k_list=(50, 100, 200, 500, 1000)):
    merged = fed_df.merge(baseline_df, on="gene", suffixes=("_fed", "_base"))
    n = len(merged)
    print(f"\nMerged on gene: {n} genes "
          f"(fed={len(fed_df)}, base={len(baseline_df)})")

    if n == 0:
        print("  ERROR: zero genes match. Check that gene IDs match between files.")
        print(f"  fed example IDs:  {fed_df['gene'].head().tolist()}")
        print(f"  base example IDs: {baseline_df['gene'].head().tolist()}")
        return merged, {}

    valid = merged[["logFC_fed", "logFC_base"]].notna().all(axis=1)
    m = merged[valid]

    r_lfc = np.corrcoef(m["logFC_fed"], m["logFC_base"])[0, 1]
    rho_lfc = m[["logFC_fed", "logFC_base"]].corr(method="spearman").iloc[0, 1]
    mae_lfc = (m["logFC_fed"] - m["logFC_base"]).abs().mean()
    rmse_lfc = np.sqrt(((m["logFC_fed"] - m["logFC_base"]) ** 2).mean())

    rank_fed = m["P.Value_fed"].rank()
    rank_base = m["P.Value_base"].rank()
    rho_rank = pd.concat([rank_fed, rank_base], axis=1).corr(method="spearman").iloc[0, 1]

    fed_deg = set(m.loc[m["adj.P.Val_fed"] < adj_p_cutoff, "gene"])
    base_deg = set(m.loc[m["adj.P.Val_base"] < adj_p_cutoff, "gene"])
    inter = fed_deg & base_deg
    union = fed_deg | base_deg
    jacc = len(inter) / len(union) if union else 1.0
    prec = len(inter) / len(fed_deg) if fed_deg else 1.0
    rec = len(inter) / len(base_deg) if base_deg else 1.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0

    base_sorted = m.sort_values("P.Value_base")["gene"].tolist()
    fed_sorted = m.sort_values("P.Value_fed")["gene"].tolist()

    print("\n" + "=" * 56)
    print(" FEDLIMMA vs R-limma BASELINE — concordance report")
    print("=" * 56)
    print(f"  n genes compared:       {n}  (valid: {valid.sum()})")
    print()
    print(f"  log2FC Pearson r:       {r_lfc:.6f}")
    print(f"  log2FC Spearman rho:    {rho_lfc:.6f}")
    print(f"  log2FC MAE:             {mae_lfc:.4e}")
    print(f"  log2FC RMSE:            {rmse_lfc:.4e}")
    print()
    print(f"  P-value rank Spearman:  {rho_rank:.6f}")
    print()
    print(f"  DEGs (adj.p < {adj_p_cutoff}):")
    print(f"    R-limma baseline:     {len(base_deg)}")
    print(f"    FedLimma:             {len(fed_deg)}")
    print(f"    intersection:         {len(inter)}")
    print(f"    Jaccard:              {jacc:.4f}")
    print(f"    Precision:            {prec:.4f}")
    print(f"    Recall:               {rec:.4f}")
    print(f"    F1:                   {f1:.4f}")
    print()
    print(f"  Top-K overlap (by P.Value):")
    for k in top_k_list:
        if k > n:
            continue
        ov = len(set(base_sorted[:k]) & set(fed_sorted[:k]))
        print(f"    top-{k:<5d}           {ov}/{k}  ({ov/k:.3f})")
    print("=" * 56)

    return merged, {
        "n": n, "r_lfc": r_lfc, "rho_lfc": rho_lfc,
        "mae_lfc": mae_lfc, "rmse_lfc": rmse_lfc,
        "rho_rank": rho_rank, "jaccard": jacc,
        "precision": prec, "recall": rec, "f1": f1,
        "n_deg_fed": len(fed_deg), "n_deg_base": len(base_deg),
    }


# ----------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--counts", required=True)
    ap.add_argument("--meta", required=True)
    ap.add_argument("--baseline", required=True)
    ap.add_argument("--group-col", required=True)
    ap.add_argument("--reference", required=True)
    ap.add_argument("--treatment", required=True)
    ap.add_argument("--covariates", default="")
    ap.add_argument("--n-clients", type=int, default=3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", required=True)
    ap.add_argument("--metrics-out", default=None)
    ap.add_argument("--min-count", type=float, default=10,
                    help="filterByExpr min.count (default 10; set 0 to disable filter)")
    ap.add_argument("--min-total-count", type=float, default=15,
                    help="filterByExpr min.total.count (default 15; set 0 to disable filter)")
    args = ap.parse_args()

    print(f"\n[load] counts:   {args.counts}")
    counts = load_counts(args.counts)
    print(f"        shape:  {counts.shape}  (genes x samples)")

    print(f"[load] meta:     {args.meta}")
    meta = load_metadata(args.meta)
    print(f"        shape:  {meta.shape}")
    print(f"        columns: {list(meta.columns)}")

    print(f"[load] baseline: {args.baseline}")
    baseline = load_baseline(args.baseline)
    print(f"        rows:   {len(baseline)}")

    common = [s for s in counts.columns if s in meta.index]
    if len(common) < counts.shape[1]:
        print(f"WARNING: dropping {counts.shape[1] - len(common)} samples not in metadata")
    counts = counts[common]
    meta = meta.loc[common]

    if args.group_col not in meta.columns:
        raise ValueError(
            f"--group-col {args.group_col!r} not in metadata columns: {list(meta.columns)}"
        )

    g = meta[args.group_col].astype(str)
    keep_mask = g.isin([args.reference, args.treatment])
    if not keep_mask.all():
        print(f"  filtering to {args.reference}/{args.treatment} only: "
              f"{keep_mask.sum()}/{len(keep_mask)} samples")
        counts = counts.loc[:, keep_mask.values]
        meta = meta.loc[keep_mask.values]
        g = g[keep_mask]

    group_int = (g == args.treatment).astype(int).values
    design = pd.DataFrame({"intercept": np.ones(len(g), dtype=int),
                           "group": group_int}, index=meta.index)
    design_cols = ["intercept", "group"]

    if args.covariates:
        for col in args.covariates.split(","):
            col = col.strip()
            if not col:
                continue
            v = meta[col]
            if v.dtype == object or str(v.dtype).startswith("category"):
                dummies = pd.get_dummies(v, prefix=col, drop_first=True).astype(int)
                for dc in dummies.columns:
                    design[dc] = dummies[dc].values
                    design_cols.append(dc)
            else:
                v_c = (v - v.mean()).values
                design[col] = v_c
                design_cols.append(col)
    print(f"[design] columns: {design_cols}")
    print(f"         samples: {design.shape[0]}  "
          f"({(group_int == 0).sum()} ref, {(group_int == 1).sum()} tx)")

    clients = split_clients(counts, design, "group",
                             n_clients=args.n_clients, seed=args.seed)
    print(f"\n[split] {len(clients)} clients:")
    for c in clients:
        n_ref = (c.design["group"] == 0).sum()
        n_tx = (c.design["group"] == 1).sum()
        print(f"        {c.name}: {c.n_samples} samples ({n_ref} ref, {n_tx} tx)")

    print(f"\n[run] FedLimma on {len(clients)} federated clients...")
    print(f"      filtering: min_count={args.min_count}, min_total_count={args.min_total_count}")
    fed_table, server = run_fedlimma(
        clients,
        design_cols=design_cols,
        contrast_idx=1,
        min_count=args.min_count,
        min_total_count=args.min_total_count,
    )

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    fed_table.to_csv(args.out, index=False)
    print(f"\n[save] {args.out}  ({len(fed_table)} genes)")

    merged, metrics = compare(fed_table, baseline)

    if args.metrics_out and metrics:
        import json
        Path(args.metrics_out).parent.mkdir(parents=True, exist_ok=True)
        with open(args.metrics_out, "w") as f:
            json.dump({k: float(v) if hasattr(v, "item") else v
                       for k, v in metrics.items()}, f, indent=2)
        print(f"[save] {args.metrics_out}")

    return fed_table, merged, metrics


if __name__ == "__main__":
    main()
