"""
node_scaling_flower_avg.py
==========================
Flower node scaling: three runs per node count, averaged, plus a warm-up.
One warm-up run first, to reduce the effect of Ray's cold start.

Run from the fedlimma directory, inside flower_env:
  python node_scaling_flower_avg.py
"""
import time, json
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
REPEATS = 3
SHARD_DIR = Path("/tmp/fedlimma_scaling_shards2")


def load_brca200():
    counts = pd.read_csv(f"{DATA}/brca_counts_filtered.txt", sep="\t",
                         index_col=0).round().astype(int)
    meta = pd.read_csv(f"{DATA}/brca_metadata.txt", sep="\t", index_col=0)
    if meta[meta.columns[0]].astype(str).tolist() == meta.index.astype(str).tolist():
        meta = meta.drop(columns=[meta.columns[0]])
    g = meta["condition"].astype(str)
    wanted = [s.strip() for s in
              open(f"{RESULTS}/r_selected_samples.txt").read().splitlines() if s.strip()]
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

    def client_fn(context: Context):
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
        design_cols=["intercept", "group"], contrast_idx=1, group_col="group",
        min_count=0.0, min_total_count=0.0,
        out_path=f"/tmp/scaling2_out_{n_nodes}.csv", min_clients=n_nodes)

    t0 = time.perf_counter()
    fl.simulation.start_simulation(
        client_fn=client_fn, num_clients=n_nodes,
        config=fl.server.ServerConfig(num_rounds=6), strategy=strategy)
    return time.perf_counter() - t0


def main():
    counts, meta, g = load_brca200()
    print(f"BRCA n={counts.shape[1]}, genes={counts.shape[0]}")

    # WARM-UP: Ray cluster'ni isitish (o'lchamaymiz)
    print("\n[warm-up] starting Ray...")
    _ = run_flower(counts, meta, g, 2)
    print("[warm-up] tugadi\n")

    results = {}
    print(f"{'nodes':>6} {'runs (s)':>30} {'mean':>8}")
    for n in NODE_COUNTS:
        times = [run_flower(counts, meta, g, n) for _ in range(REPEATS)]
        m = float(np.mean(times))
        results[n] = {"runs": times, "mean": m}
        runs_str = ", ".join(f"{t:.2f}" for t in times)
        print(f"{n:>6}   [{runs_str}]   {m:>7.2f}s")

    json.dump(results, open("node_scaling_flower_avg.json", "w"), indent=2)
    print("\n[saved] node_scaling_flower_avg.json")
    print("\n--- SUMMARY: does the mean increase monotonically? ---")
    means = [results[n]["mean"] for n in NODE_COUNTS]
    mono = all(means[i] <= means[i+1] for i in range(len(means)-1))
    print(f"  means: {[round(m,2) for m in means]}")
    print(f"  monotonic: {'yes' if mono else 'no (Ray noise dominates)'}")


if __name__ == "__main__":
    main()
