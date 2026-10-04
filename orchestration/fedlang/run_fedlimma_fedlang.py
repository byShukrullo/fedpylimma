"""
run_fedlimma_fedlang.py
========================
Runs the fedlang-py port of fedpylimma and compares the result against
the R baseline (Bottomly).

Usage, from the repository root, with fedlangpy installed in the active
environment:
  PYTHONPATH=. python orchestration/fedlang/run_fedlimma_fedlang.py
"""

import os
import time
import numpy as np
import pandas as pd

from fedlangpy.core.utils import load_plan, run_experiment
from fedlimma_fedlang import FedLimmaFLServer, FedLimmaFLClient

HERE = os.path.dirname(os.path.abspath(__file__))
PLAN = os.path.join(HERE, "fedlimma_plan.json")
DATA = os.environ.get("FEDLIMMA_DATA", "data")
RESULTS = os.environ.get("FEDLIMMA_RESULTS", "results")


def load_split():
    counts = pd.read_csv(f"{DATA}/bottomly_counts_filtered.txt",
                         sep="\t", index_col=0).round().astype(int)
    meta = pd.read_csv(f"{DATA}/bottomly_metadata.txt", sep="\t", index_col=0)
    g = meta["strain"]
    # 2-client stratified split (Bottomly standard)
    b6 = g[g == "B6"].index.tolist()
    d2 = g[g == "D2"].index.tolist()
    c1 = b6[0:5] + d2[0:6]
    c2 = b6[5:10] + d2[6:11]
    return counts, g, {"client1": c1, "client2": c2}


def make_design(counts, g, samples):
    sub = counts[samples]
    gi = (g.loc[samples] == "D2").astype(int).values
    design = pd.DataFrame(
        {"intercept": np.ones(len(samples), dtype=int), "group": gi},
        index=samples)
    return sub, design


def main():
    counts, g, split = load_split()

    # Server and clients, built before load_plan.
    server = FedLimmaFLServer(type="server",
                              design_cols=["intercept", "group"],
                              contrast_idx=1)
    clients = []
    for i, (cid, samples) in enumerate(split.items(), 1):
        sub, design = make_design(counts, g, samples)
        clients.append(FedLimmaFLClient(type="client", id=cid,
                                        counts=sub, design=design, name=cid))

    plan = load_plan(PLAN)

    print("Running fedpylimma on fedlang-py...")
    t0 = time.perf_counter()
    run_experiment(plan, server, clients, {"max_rounds": 1})
    elapsed = time.perf_counter() - t0
    print(f"\n  runtime: {elapsed:.2f}s")

    table = server.final_table
    print(f"  genes out: {len(table)}")

    # Compare against the R baseline.
    try:
        base = pd.read_csv(f"{RESULTS}/limma_UQ_centralized_results.csv")
        gene_col = "gene_id" if "gene_id" in base.columns else base.columns[0]
        base = base.rename(columns={gene_col: "gene",
                                    "log2FoldChange": "logFC",
                                    "padj": "adj.P.Val"})
        m = table.merge(base[["gene", "logFC", "adj.P.Val"]],
                        on="gene", suffixes=("_fl", "_r"))
        r = np.corrcoef(m["logFC_fl"], m["logFC_r"])[0, 1]
        deg_fl = set(m.loc[m["adj.P.Val_fl"] < 0.05, "gene"])
        deg_r = set(m.loc[m["adj.P.Val_r"] < 0.05, "gene"])
        inter, union = deg_fl & deg_r, deg_fl | deg_r
        jacc = len(inter) / len(union) if union else 1.0
        print(f"\n  vs R limma:  Pearson r = {r:.4f}   Jaccard = {jacc:.4f}")
        print(f"  DEGs: fedlang={len(deg_fl)}  R={len(deg_r)}  shared={len(inter)}")
    except FileNotFoundError:
        print("  (R baseline topilmadi, concordance o'tkazildi)")

    table.to_csv("bottomly_fedlang.csv", index=False)
    print("\n[saved] bottomly_fedlang.csv")


if __name__ == "__main__":
    main()
