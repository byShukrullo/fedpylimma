#!/usr/bin/env python3
"""
Node scalability: total runtime, server aggregation time, communication volume
as a function of the number of federated clients.

Scenario A: fixed dataset, split across more nodes (isolates federation cost).
Scenario B: fixed samples/node, more nodes = more data.

Run from the fedlimma directory, inside .venv:
  python scaling_benchmark.py --counts <cpmfilt.txt> --meta <meta> \
    --group-col condition --reference Normal --treatment Tumor \
    --scenario A --nodes 2 5 10 20 --reps 3
"""
import argparse, time, os
import numpy as np, pandas as pd

def load(counts_p, meta_p, group_col, ref, tx):
    counts = pd.read_csv(counts_p, sep='\t', index_col=0)
    meta = pd.read_csv(meta_p, sep='\t', index_col=0)
    common = [s for s in counts.columns if s in meta.index]
    counts = counts[common]; g = meta.loc[common, group_col].astype(str)
    keep = g.isin([ref, tx]); counts = counts.loc[:, keep.values]; g = g[keep]
    return counts, g, ref, tx

def make_clients(counts, g, ref, tx, node_samples):
    """node_samples: list of sample-name lists, one per node."""
    from fedlimma_core import FedLimmaClient
    clients = []
    for i, samples in enumerate(node_samples):
        sub = counts[samples]
        gi = (g.loc[samples] == tx).astype(int).values
        design = pd.DataFrame({"intercept": np.ones(len(gi), dtype=int), "group": gi},
                              index=samples)
        clients.append(FedLimmaClient(sub, design, name=f"c{i}"))
    return clients

def split_A(counts, g, ref, tx, k, seed=42):
    """Fixed data, k nodes: partition all samples into k stratified groups."""
    rng = np.random.RandomState(seed)
    normal = g[g == ref].index.tolist(); tumor = g[g == tx].index.tolist()
    rng.shuffle(normal); rng.shuffle(tumor)
    nodes = [[] for _ in range(k)]
    for i, s in enumerate(normal): nodes[i % k].append(s)
    for i, s in enumerate(tumor): nodes[i % k].append(s)
    return nodes

def split_B(counts, g, ref, tx, k, per_node=20, seed=42):
    """Fixed samples/node: each node gets per_node samples (half ref, half tx)."""
    rng = np.random.RandomState(seed)
    normal = g[g == ref].index.tolist(); tumor = g[g == tx].index.tolist()
    rng.shuffle(normal); rng.shuffle(tumor)
    h = per_node // 2
    nodes = []
    for i in range(k):
        n_i = normal[i*h:(i+1)*h]; t_i = tumor[i*h:(i+1)*h]
        if len(n_i) < h or len(t_i) < h: break
        nodes.append(n_i + t_i)
    return nodes

def comm_bytes(clients, p=2):
    """Per-round communication: each client sends XtWX [G,p,p] + XtWY [G,p]."""
    G = clients[0].counts.shape[0]
    per_client = (G*p*p + G*p) * 8   # float64
    return per_client * len(clients)

def run_once(clients):
    from fedlimma_core import run_fedlimma
    t0 = time.perf_counter()
    run_fedlimma(clients, design_cols=["intercept", "group"],
                 min_count=0, min_total_count=0)
    return time.perf_counter() - t0

def agg_time(clients, p=2, reps=20):
    """Isolate server aggregation cost: summing XtWX/XtWY across clients."""
    G = clients[0].counts.shape[0]
    stats = [{"XtWX": np.random.rand(G, p, p), "XtWY": np.random.rand(G, p)}
             for _ in clients]
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        _ = sum(c["XtWX"] for c in stats); _ = sum(c["XtWY"] for c in stats)
        ts.append(time.perf_counter() - t0)
    return np.mean(ts)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--counts', required=True); ap.add_argument('--meta', required=True)
    ap.add_argument('--group-col', required=True); ap.add_argument('--reference', required=True)
    ap.add_argument('--treatment', required=True)
    ap.add_argument('--scenario', choices=['A','B'], required=True)
    ap.add_argument('--nodes', type=int, nargs='+', required=True)
    ap.add_argument('--per-node', type=int, default=20)
    ap.add_argument('--reps', type=int, default=3)
    a = ap.parse_args()

    counts, g, ref, tx = load(a.counts, a.meta, a.group_col, a.reference, a.treatment)
    print(f"[data] {counts.shape[0]} genes, {counts.shape[1]} samples "
          f"({(g==ref).sum()} {ref}, {(g==tx).sum()} {tx})")
    print(f"\nScenario {a.scenario}")
    print(f"{'nodes':>6} {'samples/node':>13} {'total(s)':>10} {'agg(s)':>9} {'comm(MB)':>10}")
    for k in a.nodes:
        if a.scenario == 'A':
            node_samples = split_A(counts, g, ref, tx, k)
        else:
            node_samples = split_B(counts, g, ref, tx, k, a.per_node)
        if len(node_samples) < k:
            print(f"{k:>6}  (not enough samples, skipped)"); continue
        clients = make_clients(counts, g, ref, tx, node_samples)
        tot = np.mean([run_once(make_clients(counts, g, ref, tx, node_samples))
                       for _ in range(a.reps)])
        ag = agg_time(clients)
        cm = comm_bytes(clients) / 1e6
        spn = len(node_samples[0])
        print(f"{k:>6} {spn:>13} {tot:>10.2f} {ag:>9.4f} {cm:>10.1f}")

if __name__ == '__main__':
    main()
