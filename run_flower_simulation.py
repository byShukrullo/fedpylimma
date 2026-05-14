"""
run_flower_simulation.py
=========================
Run a complete federated FedLimma session locally using
flwr.simulation. This spawns N virtual clients in the same process
and runs all 6 rounds end-to-end.

This is the easiest way to validate Stage 2 against Stage 1's output:
the resulting CSV should be byte-identical (or off by floating-point
noise) to what `run_real_dataset.py` produces.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import flwr as fl
from flwr.common import Context

from flower_client import FedLimmaFlowerClient
from flower_strategy import FedLimmaStrategy


# ----------------------------------------------------------
# Splitter — same as in run_real_dataset.py
# ----------------------------------------------------------
def stratified_split_indices(group_int, n_clients, seed=42):
    rng = np.random.default_rng(seed)
    splits = [[] for _ in range(n_clients)]
    for g in np.unique(group_int):
        idx = np.where(group_int == g)[0]
        rng.shuffle(idx)
        chunks = np.array_split(idx, n_clients)
        for i, ch in enumerate(chunks):
            splits[i].extend(ch.tolist())
    return [sorted(s) for s in splits]


# ----------------------------------------------------------
def make_client_fn(args, splits, design_cols):
    """
    Build a client_fn that Flower's simulation calls for each virtual client.
    Each call needs to return a fl.client.Client instance.
    """
    # Pre-load and split data ONCE — virtual clients see only their slice
    # via on-disk shard files written next to --counts.
    counts_path = args.counts
    meta_path = args.meta

    # Detect separator
    def _sep(p):
        return "\t" if Path(p).suffix in (".tsv", ".txt") else ","

    counts = pd.read_csv(counts_path, sep=_sep(counts_path),
                          index_col=0).round().astype(int)
    meta = pd.read_csv(meta_path, sep=_sep(meta_path), index_col=0)
    if len(meta.columns):
        c0 = meta.columns[0]
        if meta[c0].astype(str).tolist() == meta.index.astype(str).tolist():
            meta = meta.drop(columns=[c0])
    common = [s for s in counts.columns if s in meta.index]
    counts = counts[common]
    meta = meta.loc[common]
    g = meta[args.group_col].astype(str)
    keep = g.isin([args.reference, args.treatment])
    counts = counts.loc[:, keep.values]
    meta = meta.loc[keep.values]

    # write per-client shards once
    shard_dir = Path(args.shard_dir)
    shard_dir.mkdir(parents=True, exist_ok=True)
    shard_paths = []
    for i, idxs in enumerate(splits):
        cnt_shard = counts.iloc[:, idxs]
        meta_shard = meta.iloc[idxs]
        cp = shard_dir / f"counts_site_{i+1}.csv"
        mp = shard_dir / f"meta_site_{i+1}.csv"
        cnt_shard.to_csv(cp)
        meta_shard.to_csv(mp)
        shard_paths.append((cp, mp))
        print(f"  [shard {i+1}] {len(idxs)} samples -> {cp.name}")

    def client_fn(context: Context) -> fl.client.Client:
        # context.node_id is unique per virtual client. Map it onto a shard.
        # In flwr 1.29 simulation the cid is in context.node_config.
        # For simplicity, we use partition-id passed via run_config.
        try:
            i = int(context.node_config.get("partition-id", 0))
        except Exception:
            i = 0
        cp, mp = shard_paths[i]
        return FedLimmaFlowerClient(
            counts_path=str(cp),
            meta_path=str(mp),
            group_col=args.group_col,
            reference=args.reference,
            treatment=args.treatment,
            covariates=args.covariates,
            client_name=f"site_{i+1}",
        )

    return client_fn


# ----------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--counts", required=True)
    ap.add_argument("--meta", required=True)
    ap.add_argument("--group-col", required=True)
    ap.add_argument("--reference", required=True)
    ap.add_argument("--treatment", required=True)
    ap.add_argument("--covariates", default="")
    ap.add_argument("--n-clients", type=int, default=3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", required=True)
    ap.add_argument("--shard-dir", default="/tmp/fedlimma_shards")
    ap.add_argument("--min-count", type=float, default=0.0)
    ap.add_argument("--min-total-count", type=float, default=0.0)
    args = ap.parse_args()

    # Build the splits up-front so we can write shards
    def _sep(p):
        return "\t" if Path(p).suffix in (".tsv", ".txt") else ","
    meta = pd.read_csv(args.meta, sep=_sep(args.meta), index_col=0)
    if len(meta.columns):
        c0 = meta.columns[0]
        if meta[c0].astype(str).tolist() == meta.index.astype(str).tolist():
            meta = meta.drop(columns=[c0])
    g = meta[args.group_col].astype(str)
    keep = g.isin([args.reference, args.treatment])
    meta_filt = meta.loc[keep.values]
    group_int = (meta_filt[args.group_col] == args.treatment).astype(int).values
    splits = stratified_split_indices(group_int, args.n_clients, seed=args.seed)
    for i, s in enumerate(splits):
        n_ref = sum(1 for j in s if group_int[j] == 0)
        n_tx = sum(1 for j in s if group_int[j] == 1)
        print(f"  site_{i+1}: {len(s)} samples ({n_ref} ref, {n_tx} tx)")

    # Build strategy + client_fn
    design_cols = ["intercept", "group"]
    if args.covariates:
        # we don't know the dummy column names yet — let the FedLimmaClient
        # build them and trust the design matrix dimension
        # For now we just match what run_real_dataset.py would produce:
        for col in args.covariates.split(","):
            col = col.strip()
            if not col:
                continue
            v = meta_filt[col]
            if v.dtype == object or str(v.dtype).startswith("category"):
                dummies = pd.get_dummies(v, prefix=col, drop_first=True)
                for dc in dummies.columns:
                    design_cols.append(dc)
            else:
                design_cols.append(col)
    print(f"  design: {design_cols}")

    strategy = FedLimmaStrategy(
        design_cols=design_cols,
        contrast_idx=1,
        group_col="group",
        min_count=args.min_count,
        min_total_count=args.min_total_count,
        out_path=args.out,
        min_clients=args.n_clients,
    )

    client_fn = make_client_fn(args, splits, design_cols)

    # Run the simulation: 6 rounds
    history = fl.simulation.start_simulation(
        client_fn=client_fn,
        num_clients=args.n_clients,
        config=fl.server.ServerConfig(num_rounds=6),
        strategy=strategy,
    )
    print("\n=== SIMULATION COMPLETE ===")
    print(history)


if __name__ == "__main__":
    main()
