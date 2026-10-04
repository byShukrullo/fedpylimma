"""
test_federated_equivalence.py
==============================
Stage 1 validation:
    Federated FedLimma on N clients
    must produce IDENTICAL output to FedLimma on 1 client (pooled).

This is the strongest internal sanity check before plugging Flower in.
"""

import numpy as np
import pandas as pd
from fedlimma_core import FedLimmaClient, run_fedlimma


# ----------------------------------------------------------
# Generate a realistic-ish RNA-seq-like dataset
# ----------------------------------------------------------
def simulate_rnaseq(n_genes=2000, n_per_group=8, seed=0,
                    n_de_up=100, n_de_down=100,
                    fc=2.0, dispersion=0.15):
    rng = np.random.default_rng(seed)
    n = 2 * n_per_group
    # baseline expression on log scale, drawn from a realistic distribution
    base_log = rng.normal(loc=4.5, scale=2.0, size=n_genes)
    base_mu = np.exp(base_log)            # baseline mean count
    # group labels
    groups = np.array([0] * n_per_group + [1] * n_per_group)
    # true log2FC vector
    true_lfc = np.zeros(n_genes)
    de_idx = rng.choice(n_genes, n_de_up + n_de_down, replace=False)
    true_lfc[de_idx[:n_de_up]] = np.log2(fc)
    true_lfc[de_idx[n_de_up:]] = -np.log2(fc)

    # Library size variation
    lib_factor = rng.uniform(0.7, 1.4, size=n)

    # Per-sample mean for each gene
    counts = np.zeros((n_genes, n), dtype=int)
    for j in range(n):
        mu = base_mu * lib_factor[j] * (2.0 ** (true_lfc * groups[j]))
        # Negative binomial sampling
        # NB parametrization: mean=mu, var = mu + mu^2 * dispersion
        size = 1.0 / dispersion
        prob = size / (size + mu)
        counts[:, j] = rng.negative_binomial(size, prob)

    gene_names = [f"gene_{i:05d}" for i in range(n_genes)]
    sample_names = [f"s{j:02d}" for j in range(n)]
    counts_df = pd.DataFrame(counts, index=gene_names, columns=sample_names)
    design_df = pd.DataFrame({
        "intercept": np.ones(n, dtype=int),
        "group": groups,
    }, index=sample_names)
    truth = pd.DataFrame({"gene": gene_names, "true_lfc": true_lfc})
    return counts_df, design_df, truth


# ----------------------------------------------------------
# Run pooled (1 client) vs federated (3 clients)
# ----------------------------------------------------------
def split_into_clients(counts_df, design_df, n_clients=3, seed=42):
    rng = np.random.default_rng(seed)
    n = counts_df.shape[1]
    # stratified split by group so each client has both groups
    groups = design_df["group"].values
    idx_by_group = {g: np.where(groups == g)[0] for g in np.unique(groups)}
    for g in idx_by_group:
        rng.shuffle(idx_by_group[g])

    splits = [[] for _ in range(n_clients)]
    for g, idx in idx_by_group.items():
        chunks = np.array_split(idx, n_clients)
        for i, ch in enumerate(chunks):
            splits[i].extend(ch.tolist())

    clients = []
    for i, idxs in enumerate(splits):
        idxs = sorted(idxs)
        cnt = counts_df.iloc[:, idxs]
        dsg = design_df.iloc[idxs]
        clients.append(FedLimmaClient(cnt, dsg, name=f"site_{i+1}"))
    return clients


def main():
    print("=" * 60)
    print("STAGE 1 VALIDATION: pooled vs federated equivalence")
    print("=" * 60)

    # 1. simulate
    print("\n[1/4] Simulating RNA-seq data...")
    counts, design, truth = simulate_rnaseq(
        n_genes=2000, n_per_group=10, seed=2024,
        n_de_up=100, n_de_down=100, fc=2.5, dispersion=0.15
    )
    print(f"      genes={counts.shape[0]}  samples={counts.shape[1]}")
    print(f"      true DE: {(truth.true_lfc != 0).sum()}")

    # 2. POOLED run (1 client = whole dataset)
    print("\n[2/4] Running POOLED FedLimma (1 client)...")
    pooled_client = FedLimmaClient(counts.copy(), design.copy(), name="pooled")
    pooled_table, pooled_server = run_fedlimma(
        [pooled_client],
        design_cols=["intercept", "group"],
        contrast_idx=1
    )

    # 3. FEDERATED run (3 clients)
    print("\n[3/4] Running FEDERATED FedLimma (3 clients)...")
    fed_clients = split_into_clients(counts, design, n_clients=3)
    for c in fed_clients:
        print(f"      {c.name}: {c.n_samples} samples")
    fed_table, fed_server = run_fedlimma(
        fed_clients,
        design_cols=["intercept", "group"],
        contrast_idx=1
    )

    # 4. compare
    print("\n[4/4] Comparing pooled vs federated...")
    merged = pooled_table.merge(fed_table, on="gene", suffixes=("_pool", "_fed"))

    diff_lfc = (merged["logFC_pool"] - merged["logFC_fed"]).abs()
    diff_t = (merged["t_pool"] - merged["t_fed"]).abs()
    diff_p = (merged["P.Value_pool"] - merged["P.Value_fed"]).abs()
    diff_adj = (merged["adj.P.Val_pool"] - merged["adj.P.Val_fed"]).abs()

    print(f"\n      log2FC      max abs diff = {diff_lfc.max():.2e}")
    print(f"      t-stat      max abs diff = {diff_t.max():.2e}")
    print(f"      P.Value     max abs diff = {diff_p.max():.2e}")
    print(f"      adj.P.Val   max abs diff = {diff_adj.max():.2e}")

    # also Pearson correlations
    r_lfc = np.corrcoef(merged["logFC_pool"], merged["logFC_fed"])[0, 1]
    r_t = np.corrcoef(merged["t_pool"], merged["t_fed"])[0, 1]
    print(f"\n      Pearson r (log2FC)  = {r_lfc:.10f}")
    print(f"      Pearson r (t-stat)  = {r_t:.10f}")

    # DEG concordance
    pool_deg = set(pooled_table[pooled_table["adj.P.Val"] < 0.05]["gene"])
    fed_deg = set(fed_table[fed_table["adj.P.Val"] < 0.05]["gene"])
    inter = pool_deg & fed_deg
    union = pool_deg | fed_deg
    jacc = len(inter) / len(union) if union else 1.0
    print(f"\n      Pooled DEGs (adj.p<0.05): {len(pool_deg)}")
    print(f"      Fed    DEGs (adj.p<0.05): {len(fed_deg)}")
    print(f"      Jaccard:                  {jacc:.4f}")

    # Recovery vs ground truth (sanity)
    true_de = set(truth[truth["true_lfc"] != 0]["gene"])
    print(f"\n      True DEGs:                {len(true_de)}")
    print(f"      Pooled recall:            "
          f"{len(pool_deg & true_de) / len(true_de):.3f}")
    print(f"      Fed    recall:            "
          f"{len(fed_deg & true_de) / len(true_de):.3f}")

    # PASS / FAIL
    print("\n" + "=" * 60)
    if diff_lfc.max() < 1e-6 and diff_t.max() < 1e-6 and jacc > 0.999:
        print(" PASS — federated == pooled at numerical precision")
    elif diff_lfc.max() < 1e-3 and r_lfc > 0.9999:
        print(" NEAR-PASS — small numerical drift, likely from voom LOWESS interpolation")
    else:
        print(" FAIL — math diverges, investigate")
    print("=" * 60)

    return merged, pooled_table, fed_table


if __name__ == "__main__":
    merged, pool, fed = main()
