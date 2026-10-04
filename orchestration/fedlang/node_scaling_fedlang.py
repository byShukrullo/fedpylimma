"""
node_scaling_fedlang.py
========================
Node scaling on BRCA (n=200): standalone (core) against fedlang-py.
Runtime at 2, 3, 5 and 10 nodes for each framework.

Usage, from the repository root, with fedlangpy installed in the active
environment:
  PYTHONPATH=. python orchestration/fedlang/node_scaling_fedlang.py
"""

import os
import time
import json
import numpy as np
import pandas as pd

from fedlangpy.core.utils import load_plan, run_experiment
from fedlimma_core import FedLimmaClient, FedLimmaServer, run_fedlimma
from fedlimma_fedlang import FedLimmaFLServer, FedLimmaFLClient

HERE = os.path.dirname(os.path.abspath(__file__))
PLAN = os.path.join(HERE, "fedlimma_plan.json")
DATA = os.environ.get("FEDLIMMA_DATA", "data")
RESULTS = os.environ.get("FEDLIMMA_RESULTS", "results")
NODE_COUNTS = [2, 3, 5, 10]


def load_brca200():
    counts = pd.read_csv(f"{DATA}/brca_counts_filtered.txt",
                         sep="\t", index_col=0).round().astype(int)
    meta = pd.read_csv(f"{DATA}/brca_metadata.txt", sep="\t", index_col=0)
    if meta[meta.columns[0]].astype(str).tolist() == meta.index.astype(str).tolist():
        meta = meta.drop(columns=[meta.columns[0]])
    g = meta["condition"]
    wanted = [s.strip() for s in
              open(f"{RESULTS}/r_selected_samples.txt").read().splitlines()
              if s.strip()]
    present = [s for s in wanted if s in counts.columns]
    return counts[present], g.loc[present]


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


def make_design(counts, g, sample_idx):
    samples = counts.columns[sample_idx].tolist()
    sub = counts[samples]
    gi = (g.loc[samples] == "Tumor").astype(int).values
    design = pd.DataFrame(
        {"intercept": np.ones(len(samples), dtype=int), "group": gi},
        index=samples)
    return sub, design


# ----- STANDALONE (core federated) -----
def run_standalone(counts, g, n_nodes):
    splits = split_indices(g, n_nodes)
    clients = []
    for idxs in splits:
        if len(idxs) < 2:
            continue
        sub, design = make_design(counts, g, idxs)
        clients.append(FedLimmaClient(sub, design, name="x"))
    t0 = time.perf_counter()
    run_fedlimma(clients, design_cols=["intercept", "group"], contrast_idx=1)
    return time.perf_counter() - t0


# ----- FEDLANG-PY -----
def run_fedlang(counts, g, n_nodes):
    splits = split_indices(g, n_nodes)
    server = FedLimmaFLServer(type="server",
                              design_cols=["intercept", "group"], contrast_idx=1)
    clients = []
    for i, idxs in enumerate(splits, 1):
        if len(idxs) < 2:
            continue
        sub, design = make_design(counts, g, idxs)
        clients.append(FedLimmaFLClient(type="client", id=f"client{i}",
                                        counts=sub, design=design, name=f"client{i}"))
    plan = load_plan(PLAN)
    t0 = time.perf_counter()
    run_experiment(plan, server, clients, {"max_rounds": 1})
    return time.perf_counter() - t0


def main():
    counts, g = load_brca200()
    print(f"BRCA n={counts.shape[1]}, genes={counts.shape[0]}\n")

    results = {"standalone": {}, "fedlang": {}}

    print(f"{'nodes':>6} {'standalone':>12} {'fedlang-py':>12}")
    for n in NODE_COUNTS:
        # Mean of three repetitions.
        st = np.mean([run_standalone(counts, g, n) for _ in range(3)])
        fl = np.mean([run_fedlang(counts, g, n) for _ in range(3)])
        results["standalone"][n] = st
        results["fedlang"][n] = fl
        print(f"{n:>6} {st:>11.3f}s {fl:>11.3f}s")

    json.dump(results, open("node_scaling_fedlang.json", "w"), indent=2)
    print("\n[saved] node_scaling_fedlang.json")


if __name__ == "__main__":
    main()
