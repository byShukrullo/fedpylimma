"""
node_scaling_flower.py
=======================
BRCA n=200 da Flower node-scaling: 2,3,5,10 node bo'yicha runtime.
Mavjud flower_client / flower_strategy ni ishlatadi.

Ishga tushirish (flower_env ichida, fedlimma papkasida):
  python node_scaling_flower.py
"""

import time
import json
from pathlib import Path

import numpy as np
import pandas as pd
import flwr as fl
from flwr.common import Context

from flower_client import FedLimmaFlowerClient
from flower_strategy import FedLimmaStrategy

DATA = "../federated-dea-comparison/data"
RESULTS = "../federated-dea-comparison/results"
NODE_COUNTS = [2, 3, 5, 10]
SHARD_DIR = Path("/tmp/fedlimma_scaling_shards")


def load_brca200():
    counts = pd.read_csv(f"{DATA}/brca_counts_filtered.txt",
                         sep="\t", index_col=0).round().astype(int)
    meta = pd.read_csv(f"{DATA}/brca_metadata.txt", sep="\t", index_col=0)
    if meta[meta.columns[0]].astype(str).tolist() == meta.index.astype(str).tolist():
        meta = meta.drop(columns=[meta.columns[0]])
    g = meta["condition"].astype(str)
    wanted = [s.strip() for s in
              open(f"{RESULTS}/r_selected_samples.txt").read().splitlines()
              if s.strip()]
    present = [s for s in wanted if s in counts.columns]
    return counts[present], meta.loc[present], g.loc[present]


def split_indices(g, n_nodes, seed=42):
    rng = np.random.default_rng(seed)
    gi = (g == "Tumor").astype(int).values
    splits = [[] for _ in range(n_nodes)]
    for gv in np.unique(gi):
        idx = np.where(gi == gv)[0]
        rng.shuffle(idx)
        for i, ch in enumerate(np.array_split(idx, n_nodes)):
            splits[i].extend(ch.tolist())
    return [sorted(s) for s in splits]


def run_flower(counts, meta, g, n_nodes):
    splits = split_indices(g, n_nodes)
    SHARD_DIR.mkdir(parents=True, exist_ok=True)
    shard_paths = []
    for i, idxs in enumerate(splits):
        cp = SHARD_DIR / f"counts_{n_nodes}_{i+1}.csv"
        mp = SHARD_DIR / f"meta_{n_nodes}_{i+1}.csv"
        counts.iloc[:, idxs].to_csv(cp)
        meta.iloc[idxs].to_csv(mp)
        shard_paths.append((cp, mp))

    def client_fn(context: Context) -> fl.client.Client:
        try:
            i = int(context.node_config.get("partition-id", 0))
        except Exception:
            i = 0
        cp, mp = shard_paths[i]
        return FedLimmaFlowerClient(
            counts_path=str(cp), meta_path=str(mp),
            group_col="condition", reference="Normal", treatment="Tumor",
            covariates="", client_name=f"site_{i+1}")

    strategy = FedLimmaStrategy(
        design_cols=["intercept", "group"], contrast_idx=1,
        group_col="group", min_count=0.0, min_total_count=0.0,
        out_path=f"/tmp/scaling_out_{n_nodes}.csv", min_clients=n_nodes)

    t0 = time.perf_counter()
    fl.simulation.start_simulation(
        client_fn=client_fn, num_clients=n_nodes,
        config=fl.server.ServerConfig(num_rounds=6), strategy=strategy)
    return time.perf_counter() - t0


def main():
    counts, meta, g = load_brca200()
    print(f"BRCA n={counts.shape[1]}, genes={counts.shape[0]}\n")
    results = {}
    print(f"{'nodes':>6} {'flower':>12}")
    for n in NODE_COUNTS:
        # Flower sekin, 1 marta o'lchaymiz (har run ~5-30s)
        t = run_flower(counts, meta, g, n)
        results[n] = t
        print(f"{n:>6} {t:>11.3f}s")
    json.dump(results, open("node_scaling_flower.json", "w"), indent=2)
    print("\n[saved] node_scaling_flower.json")


if __name__ == "__main__":
    main()
