"""
node_scalability.py
====================
How does the number of nodes affect runtime in the federated version?

Two scenarios:
  A) PARTITIONING: the same data split across more nodes, total held fixed
                   -> pure federated overhead
  B) SCALING     : a fixed number of samples per node, so the total grows
                   with the node count -> real-world scaling, as more
                   centres join

For each of them, the following is measured:
  - runtime (umumiy wall-clock)
  - communication (har round payload, baytlarda)
  - aggregation (server tomonda yig'ish vaqti, client compute'dan alohida)

Run from the fedlimma directory, inside fedlimma/.venv:
  python node_scalability.py
"""

import time
import json
from pathlib import Path

import numpy as np
import pandas as pd

from fedlimma_core import FedLimmaClient, FedLimmaServer

COMP_DIR = Path.home() / "federated-dea-comparison"
DATA_DIR = COMP_DIR / "data"


# ----------------------------------------------------------
# Data
# ----------------------------------------------------------
def load_brca(subset_n=200, seed=42):
    counts = pd.read_csv(DATA_DIR / "brca_counts_filtered.txt",
                         sep="\t", index_col=0).round().astype(int)
    meta = pd.read_csv(DATA_DIR / "brca_metadata.txt", sep="\t", index_col=0)
    if meta[meta.columns[0]].astype(str).tolist() == meta.index.astype(str).tolist():
        meta = meta.drop(columns=[meta.columns[0]])
    common = [s for s in counts.columns if s in meta.index]
    counts, meta = counts[common], meta.loc[common]
    g = meta["condition"].astype(str)
    keep = g.isin(["Normal", "Tumor"])
    counts, meta, g = counts.loc[:, keep.values], meta.loc[keep.values], g[keep]
    # balanced subset
    rng = np.random.default_rng(seed)
    gi = (g == "Tumor").astype(int).values
    ref = np.where(gi == 0)[0]; tx = np.where(gi == 1)[0]
    rng.shuffle(ref); rng.shuffle(tx)
    half = subset_n // 2
    sel = sorted(np.concatenate([ref[:half], tx[:half]]).tolist())
    return counts.iloc[:, sel], g.iloc[sel]


def make_clients(counts, g, n_nodes, seed=42):
    """Stratified split into n_nodes (both groups in each)."""
    rng = np.random.default_rng(seed)
    group_int = (g == "Tumor").astype(int).values
    splits = [[] for _ in range(n_nodes)]
    for gv in np.unique(group_int):
        idx = np.where(group_int == gv)[0]
        rng.shuffle(idx)
        for i, ch in enumerate(np.array_split(idx, n_nodes)):
            splits[i].extend(ch.tolist())
    clients = []
    for i, idxs in enumerate(splits):
        idxs = sorted(idxs)
        if len(idxs) < 2:
            continue
        cnt = counts.iloc[:, idxs]
        design = pd.DataFrame(
            {"intercept": np.ones(len(idxs), dtype=int),
             "group": group_int[idxs]}, index=cnt.columns)
        clients.append(FedLimmaClient(cnt, design, name=f"node_{i+1}"))
    return clients


# ----------------------------------------------------------
# Instrumented run — client compute vs server aggregation alohida
# ----------------------------------------------------------
def _nbytes(obj):
    total = 0
    if isinstance(obj, dict):
        for v in obj.values():
            total += _nbytes(v)
    elif isinstance(obj, np.ndarray):
        total += obj.nbytes
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            total += _nbytes(v)
    elif isinstance(obj, (int, float, np.integer, np.floating)):
        total += 8
    return total


def run_instrumented(clients):
    """Returns total_time, agg_time, comm_bytes."""
    server = FedLimmaServer(["intercept", "group"], contrast_idx=1)
    agg_time = 0.0
    comm_bytes = 0
    t_total = time.perf_counter()

    # R1
    sf = [c.local_filter_stats(group_col="group") for c in clients]
    comm_bytes += sum(_nbytes(s) for s in sf)
    ta = time.perf_counter()
    keep = server.aggregate_filter(sf, 10, 15)
    agg_time += time.perf_counter() - ta
    for c in clients:
        c.apply_gene_filter(keep)

    # R2
    su = [c.local_uq_factor(server.n_allzero) for c in clients]
    comm_bytes += sum(_nbytes(s) for s in su)
    ta = time.perf_counter()
    nf = server.aggregate_uq(su)
    agg_time += time.perf_counter() - ta
    for c, f in zip(clients, nf):
        c.set_norm_factors(f)

    # R3
    sv = [c.local_voom_stats() for c in clients]
    comm_bytes += sum(_nbytes(s) for s in sv)
    ta = time.perf_counter()
    beta0 = server.aggregate_unweighted_fit(sv)
    agg_time += time.perf_counter() - ta
    for c in clients:
        c._beta_cache = beta0

    # R4
    sr = [c.local_residuals(beta0) for c in clients]
    comm_bytes += sum(_nbytes(s) for s in sr)
    ta = time.perf_counter()
    mean_lc, sigma = server.aggregate_residuals(sr)
    vfunc = server.fit_voom_trend(mean_lc, sigma)
    agg_time += time.perf_counter() - ta
    for c in clients:
        c.compute_weights(vfunc)

    # R5
    sw = [c.local_weighted_xtx_xty() for c in clients]
    comm_bytes += sum(_nbytes(s) for s in sw)
    ta = time.perf_counter()
    beta_w = server.aggregate_weighted_fit(sw)
    agg_time += time.perf_counter() - ta
    for c in clients:
        c._beta_cache = beta_w

    # R6
    sws = [c.local_weighted_ss(beta_w) for c in clients]
    comm_bytes += sum(_nbytes(s) for s in sws)
    ta = time.perf_counter()
    server.aggregate_weighted_ss(sws)
    server.ebayes()
    server.top_table()
    agg_time += time.perf_counter() - ta

    total = time.perf_counter() - t_total
    return total, agg_time, comm_bytes


# ----------------------------------------------------------
# MAIN
# ----------------------------------------------------------
def main():
    print("Loading BRCA...")
    counts_full, g_full = load_brca(subset_n=200)
    print(f"  genes={counts_full.shape[0]} samples={counts_full.shape[1]}")

    results = {"partitioning": [], "scaling": []}
    node_counts = [2, 3, 5, 8, 10, 15, 20]

    # ===== STSENARIY A: PARTITIONING (bir xil 200 sample) =====
    print("\n" + "=" * 64)
    print(" A) PARTITIONING — bir xil 200 sample, ko'proq node")
    print("=" * 64)
    print(f"  {'nodes':>6} {'total(s)':>10} {'agg(s)':>10} {'comm(MB)':>10} "
          f"{'sample/node':>12}")
    for n in node_counts:
        clients = make_clients(counts_full, g_full, n)
        # 3 marta o'lchab o'rtacha (shovqinni kamaytirish)
        runs = [run_instrumented(make_clients(counts_full, g_full, n))
                for _ in range(3)]
        total = np.mean([r[0] for r in runs])
        agg = np.mean([r[1] for r in runs])
        comm = runs[0][2]
        spn = counts_full.shape[1] / len(clients)
        print(f"  {len(clients):>6} {total:>10.3f} {agg:>10.4f} "
              f"{comm/1e6:>10.2f} {spn:>12.1f}")
        results["partitioning"].append({
            "n_nodes": len(clients), "total_s": total, "agg_s": agg,
            "comm_mb": comm / 1e6, "samples_per_node": spn})

    # ===== STSENARIY B: SCALING (har node 20 sample) =====
    print("\n" + "=" * 64)
    print(" B) SCALING — har node 20 sample (10N+10T), jami o'sadi")
    print("=" * 64)
    print(f"  {'nodes':>6} {'total_samp':>11} {'total(s)':>10} {'agg(s)':>10} "
          f"{'comm(MB)':>10}")
    PER_NODE = 20  # 10 Normal + 10 Tumor har node
    # Normal is the limiting group in BRCA (~114), so draw from the full pool
    # (subset emas). Maksimal node = 114 // 10 = 11 ta.
    counts_big = pd.read_csv(DATA_DIR / "brca_counts_filtered.txt",
                             sep="\t", index_col=0).round().astype(int)
    meta_big = pd.read_csv(DATA_DIR / "brca_metadata.txt", sep="\t", index_col=0)
    if meta_big[meta_big.columns[0]].astype(str).tolist() == meta_big.index.astype(str).tolist():
        meta_big = meta_big.drop(columns=[meta_big.columns[0]])
    common = [s for s in counts_big.columns if s in meta_big.index]
    counts_big, meta_big = counts_big[common], meta_big.loc[common]
    g_big = meta_big["condition"].astype(str)
    keep = g_big.isin(["Normal", "Tumor"])
    counts_big, g_big = counts_big.loc[:, keep.values], g_big[keep]
    norm_idx = np.where((g_big == "Normal").values)[0]
    tum_idx = np.where((g_big == "Tumor").values)[0]
    print(f"  (pool: {len(norm_idx)} Normal, {len(tum_idx)} Tumor "
          f"-> max {len(norm_idx)//10} nodes)")
    for n in node_counts:
        need = n * (PER_NODE // 2)
        if need > len(norm_idx) or need > len(tum_idx):
            print(f"  {n:>6}  -- not enough samples (need {need} per group), skipped")
            continue
        # a separate block of samples for each node
        clients = []
        group_all = (g_big == "Tumor").astype(int).values
        clients = []
        for i in range(n):
            ns = norm_idx[i*10:(i+1)*10]
            ts = tum_idx[i*10:(i+1)*10]
            idxs = sorted(np.concatenate([ns, ts]).tolist())
            cnt = counts_big.iloc[:, idxs]
            design = pd.DataFrame(
                {"intercept": np.ones(len(idxs), dtype=int),
                 "group": group_all[idxs]}, index=cnt.columns)
            clients.append(FedLimmaClient(cnt, design, name=f"node_{i+1}"))
        runs = [run_instrumented(clients) for _ in range(3)]
        total = np.mean([r[0] for r in runs])
        agg = np.mean([r[1] for r in runs])
        comm = runs[0][2]
        print(f"  {n:>6} {n*PER_NODE:>11} {total:>10.3f} {agg:>10.4f} "
              f"{comm/1e6:>10.2f}")
        results["scaling"].append({
            "n_nodes": n, "total_samples": n * PER_NODE,
            "total_s": total, "agg_s": agg, "comm_mb": comm / 1e6})

    with open("node_scalability.json", "w") as f:
        json.dump(results, f, indent=2, default=float)
    print("\n[saved] node_scalability.json")


if __name__ == "__main__":
    main()
