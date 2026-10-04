#!/usr/bin/env python3
"""
Batch-effect experiment: do site indicator covariates remove the batch effect?

Three cases are compared:
  CLEAN   : data without a batch effect           -> the ground truth
  NAIVE   : data with a batch effect, ~ group     -> uncorrected
  ADJUSTED: data with a batch effect, ~ group+site -> corrected

Each case is run both federated (across sites) and pooled (one client), which
also shows that exactness holds when p > 2.

Usage:
  python batch_effect_experiment.py --counts counts.txt --meta meta.txt \
      --group-col strain --reference B6 --treatment D2 --outdir OUTDIR
"""
import argparse, os, sys
import numpy as np
import pandas as pd

try:
    from fedlimma_core import FedLimmaClient, run_fedlimma
except ImportError as e:
    sys.exit(f"could not import fedlimma_core: {e}\n"
             f"run this from the repository root with PYTHONPATH=.")

ALIASES = {
    "padj":  ["padj","adj.P.Val","adj_P_Val","adj_pval","adj_p","FDR","qvalue","adjP"],
    "logfc": ["log2FoldChange","logFC","log2FC","log2_fold_change","coef","beta"],
    "gene":  ["gene_id","gene","Gene","genes","id"],
}

def norm_table(df):
    """Bring the run_fedlimma output to a common set of column names."""
    df = df.reset_index()
    cols = {}
    for kind, names in ALIASES.items():
        for a in names:
            if a in df.columns:
                cols[kind] = a; break
    if "logfc" not in cols or "padj" not in cols:
        sys.exit(f"unrecognised top_table columns: {list(df.columns)}")
    g = cols.get("gene", df.columns[0])
    out = df[[g, cols["logfc"], cols["padj"]]].copy()
    out.columns = ["gene","logfc","padj"]
    return out.set_index("gene")

# ---------------------------------------------------------------- split
def assign_sites(groups, props, seed):
    """
    Distribute the samples across sites so that the group ratio differs from
    site to site (group imbalance), which makes the batch effect partly
    confounded with the group effect. That is exactly the case where the
    correction is needed.
    """
    rng = np.random.default_rng(seed)
    levels = list(pd.unique(groups))
    site_of = np.empty(len(groups), dtype=int)
    props = np.asarray(props, dtype=float)
    for li, lev in enumerate(levels):
        idx = np.where(groups == lev)[0]
        rng.shuffle(idx)
        # props for the first group, reversed for the second -> imbalance
        w = props if li == 0 else props[::-1]
        w = w / w.sum()
        cuts = (np.cumsum(w) * len(idx)).astype(int)[:-1]
        for s, chunk in enumerate(np.split(idx, cuts)):
            site_of[chunk] = s
    return site_of

def inject_batch(counts, site_of, frac_genes, sd, seed):
    """Site-specific, gene-specific multiplicative shift (additive in log space)."""
    rng = np.random.default_rng(seed + 1000)
    G, n = counts.shape
    out = counts.values.astype(float).copy()
    n_sites = site_of.max() + 1
    touched = np.zeros(G, dtype=bool)
    for s in range(n_sites):
        sel = rng.random(G) < frac_genes
        touched |= sel
        delta = rng.normal(0.0, sd, size=G) * sel
        cols = np.where(site_of == s)[0]
        out[:, cols] *= np.exp(delta)[:, None]
    return pd.DataFrame(np.rint(out), index=counts.index, columns=counts.columns), touched.sum()

# ---------------------------------------------------------------- runs
def make_clients(counts, design, site_of, federated):
    if not federated:
        return [FedLimmaClient(counts, design, name="pooled")]
    cl = []
    for s in range(site_of.max() + 1):
        cols = np.where(site_of == s)[0]
        cl.append(FedLimmaClient(counts.iloc[:, cols], design.iloc[cols], name=f"site_{s+1}"))
    return cl

def run_case(counts, design, design_cols, site_of, federated, label):
    print(f"\n----- {label} ({'federated' if federated else 'pooled'}), "
          f"design: {design_cols} -----")
    clients = make_clients(counts, design, site_of, federated)
    res = run_fedlimma(clients, design_cols, contrast_idx=1,
                       min_count=0, min_total_count=0)
    # run_fedlimma returns a (top_table, server) tuple; handle both shapes
    tab = res[0] if isinstance(res, tuple) else res
    return norm_table(tab)

# ---------------------------------------------------------------- metrics
def degset(t, two=False):
    ok = t["padj"].notna() & (t["padj"] < 0.05)
    if two: ok &= t["logfc"].abs() >= 1
    return set(t.index[ok])

def compare(a, b, la, lb):
    common = a.index.intersection(b.index)
    x, y = a.loc[common, "logfc"], b.loc[common, "logfc"]
    d = (y - x).abs()
    A, B = degset(a.loc[common]), degset(b.loc[common])
    i, u = len(A & B), len(A | B)
    return dict(label=f"{lb} vs {la}", n=len(common),
                max_abs_diff=d.max(), rmse=float(np.sqrt(((y-x)**2).mean())),
                pearson=float(np.corrcoef(x, y)[0,1]),
                jaccard=(i/u if u else float("nan")),
                f1=(2*i/(len(A)+len(B)) if (len(A)+len(B)) else float("nan")),
                degs_a=len(A), degs_b=len(B))

def show(rows, title):
    print("\n" + "=" * 92); print(title); print("=" * 92)
    print(f"{'comparison':38s} {'n':>7s} {'max|d|':>11s} {'RMSE':>9s} {'r':>10s} {'Jaccard':>8s} {'F1':>8s}")
    print("-" * 92)
    for r in rows:
        print(f"{r['label']:38s} {r['n']:7,d} {r['max_abs_diff']:11.3e} {r['rmse']:9.4f} "
              f"{r['pearson']:10.6f} {r['jaccard']:8.4f} {r['f1']:8.4f}")

# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--counts", required=True)
    ap.add_argument("--meta", required=True)
    ap.add_argument("--group-col", required=True)
    ap.add_argument("--reference", required=True)
    ap.add_argument("--treatment", required=True)
    ap.add_argument("--n-sites", type=int, default=3)
    ap.add_argument("--props", default="0.6,0.3,0.1",
                    help="share of the first group per site, which sets the imbalance")
    ap.add_argument("--batch-sd", type=float, default=0.8,
                    help="standard deviation of the batch shift on the log scale")
    ap.add_argument("--batch-frac", type=float, default=0.4,
                    help="fraction of genes affected at each site")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--outdir", default="batch_effect_out")
    ap.add_argument("--r-baseline", default=None,
                    help="R limma result with the ~group+site design, used in stage 3")
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    counts = pd.read_csv(args.counts, sep="\t", index_col=0)
    meta   = pd.read_csv(args.meta,   sep="\t", index_col=0)
    common = [c for c in counts.columns if c in meta.index]
    counts, meta = counts[common], meta.loc[common]
    g = meta[args.group_col].astype(str).values
    keep = np.isin(g, [args.reference, args.treatment])
    counts, meta, g = counts.loc[:, keep], meta.loc[keep], g[keep]
    gi = (g == args.treatment).astype(int)
    print(f"[data] {counts.shape[0]:,} genes x {counts.shape[1]} samples  "
          f"({args.reference}={np.sum(gi==0)}, {args.treatment}={np.sum(gi==1)})")

    props = [float(x) for x in args.props.split(",")]
    assert len(props) == args.n_sites, "--props must have as many values as --n-sites"
    site_of = assign_sites(g, props, args.seed)
    print("[sites] " + " | ".join(
        f"site_{s+1}: n={np.sum(site_of==s)} "
        f"({args.reference}={np.sum((site_of==s)&(gi==0))}, "
        f"{args.treatment}={np.sum((site_of==s)&(gi==1))})"
        for s in range(args.n_sites)))

    batched, n_touched = inject_batch(counts, site_of, args.batch_frac, args.batch_sd, args.seed)
    print(f"[batch] {n_touched:,} genes affected in at least one site "
          f"(sd={args.batch_sd}, frac={args.batch_frac})")

    base = pd.DataFrame({"intercept": np.ones(len(gi), int), "group": gi},
                        index=counts.columns)
    cols_naive = ["intercept", "group"]
    des_adj = base.copy(); cols_adj = list(cols_naive)
    for s in range(1, args.n_sites):                 # s=0 is the reference level
        des_adj[f"site_{s+1}"] = (site_of == s).astype(int)
        cols_adj.append(f"site_{s+1}")

    # --- runs ---
    clean_pool = run_case(counts,  base,    cols_naive, site_of, False, "CLEAN")
    naive_fed  = run_case(batched, base,    cols_naive, site_of, True,  "NAIVE")
    naive_pool = run_case(batched, base,    cols_naive, site_of, False, "NAIVE")
    adj_fed    = run_case(batched, des_adj, cols_adj,   site_of, True,  "ADJUSTED")
    adj_pool   = run_case(batched, des_adj, cols_adj,   site_of, False, "ADJUSTED")

    for nm, t in [("clean_pooled",clean_pool),("naive_federated",naive_fed),
                  ("naive_pooled",naive_pool),("adjusted_federated",adj_fed),
                  ("adjusted_pooled",adj_pool)]:
        t.to_csv(os.path.join(args.outdir, f"{nm}.csv"))
    pd.DataFrame({"sample": counts.columns, "group": g,
                  "site": [f"site_{s+1}" for s in site_of]}).to_csv(
        os.path.join(args.outdir, "site_assignment.csv"), index=False)
    batched.to_csv(os.path.join(args.outdir, "counts_batched.txt"), sep="\t", float_format="%.0f")

    show([compare(naive_pool, naive_fed, "pooled", "federated"),
          compare(adj_pool,   adj_fed,   "pooled", "federated")],
         f"1. EXACTNESS: federated vs pooled  (p=2 and p={len(cols_adj)})")
    print("   -> if both are around 1e-13, exactness survives the added covariates")

    show([compare(clean_pool, naive_fed, "clean truth", "NAIVE   "),
          compare(clean_pool, adj_fed,   "clean truth", "ADJUSTED")],
         "2. BATCH CORRECTION: how close each one is to the true answer")
    print("   -> a lower RMSE and a higher r and Jaccard for ADJUSTED means the correction worked")
    if args.r_baseline and os.path.exists(args.r_baseline):
        rb = pd.read_csv(args.r_baseline)
        cols = {}
        for kind, names in ALIASES.items():
            for a in names:
                if a in rb.columns: cols[kind] = a; break
        rb = rb[[cols.get("gene", rb.columns[0]), cols["logfc"], cols["padj"]]]
        rb.columns = ["gene","logfc","padj"]; rb = rb.set_index("gene")
        rb.index = rb.index.astype(str)
        adj_pool.index = adj_pool.index.astype(str)
        adj_fed.index = adj_fed.index.astype(str)
        show([compare(rb, adj_pool, "R limma", "this work, pooled   "),
              compare(rb, adj_fed,  "R limma", "this work, federated")],
             f"3. FAITHFULNESS at p={len(cols_adj)}: against R limma with ~group+site")
        print("   -> an r around 0.9999 means the covariate design is still faithful to R")
    elif args.r_baseline:
        print(f"\n[note] R baseline not found: {args.r_baseline}")

    print(f"\n[saved] {args.outdir}/")

if __name__ == "__main__":
    main()
