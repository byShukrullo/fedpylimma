"""
run_fedlimma_fedlang_brca_cpm.py
=================================
The same run as run_fedlimma_fedlang_brca.py, the 200 samples the R
baseline selects across two clients, but on the CPM-filtered count
matrix. It shows that the port does not depend on the gene filtering
choice.

Counts:   brca_counts_cpmfilt.txt
Baseline: brca_limma_UQ_centralized_results.csv
Writes:   brca_fedlang_cpm.csv

Usage, from the repository root, with fedlangpy installed in the active
environment:
  PYTHONPATH=. python orchestration/fedlang/run_fedlimma_fedlang_brca_cpm.py

Data locations default to data/ and results/ inside the repository and can be
pointed elsewhere with FEDLIMMA_DATA and FEDLIMMA_RESULTS.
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


def load_brca_split():
    counts = pd.read_csv(f"{DATA}/brca_counts_cpmfilt.txt",
                         sep="\t", index_col=0).round().astype(int)
    meta = pd.read_csv(f"{DATA}/brca_metadata.txt", sep="\t", index_col=0)
    if meta[meta.columns[0]].astype(str).tolist() == meta.index.astype(str).tolist():
        meta = meta.drop(columns=[meta.columns[0]])
    g = meta["condition"]

    # Exactly the 200 samples the R baseline selected.
    wanted = [s.strip() for s in
              open(f"{RESULTS}/r_selected_samples.txt").read().splitlines()
              if s.strip()]
    present = [s for s in wanted if s in counts.columns]
    counts = counts[present]
    g = g.loc[present]

    # 2-client stratified split
    normal = g[g == "Normal"].index.tolist()
    tumor = g[g == "Tumor"].index.tolist()
    half_n, half_t = len(normal) // 2, len(tumor) // 2
    c1 = normal[:half_n] + tumor[:half_t]
    c2 = normal[half_n:] + tumor[half_t:]
    return counts, g, {"client1": c1, "client2": c2}


def make_design(counts, g, samples):
    sub = counts[samples]
    gi = (g.loc[samples] == "Tumor").astype(int).values
    design = pd.DataFrame(
        {"intercept": np.ones(len(samples), dtype=int), "group": gi},
        index=samples)
    return sub, design


def main():
    counts, g, split = load_brca_split()
    print(f"BRCA: {counts.shape[0]} genes, {counts.shape[1]} samples")
    for cid, s in split.items():
        vc = g.loc[s].value_counts().to_dict()
        print(f"  {cid}: {len(s)} samples {vc}")

    server = FedLimmaFLServer(type="server",
                              design_cols=["intercept", "group"],
                              contrast_idx=1)
    clients = []
    for cid, samples in split.items():
        sub, design = make_design(counts, g, samples)
        clients.append(FedLimmaFLClient(type="client", id=cid,
                                        counts=sub, design=design, name=cid))

    plan = load_plan(PLAN)

    print("\nRunning fedpylimma (BRCA) on fedlang-py...")
    t0 = time.perf_counter()
    run_experiment(plan, server, clients, {"max_rounds": 1})
    elapsed = time.perf_counter() - t0
    print(f"\n  runtime: {elapsed:.2f}s")

    table = server.final_table
    print(f"  genes out: {len(table)}")

    try:
        base = pd.read_csv(f"{RESULTS}/brca_limma_UQ_centralized_results.csv")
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
        print("  (R baseline topilmadi)")

    table.to_csv("brca_fedlang_cpm.csv", index=False)
    print("\n[saved] brca_fedlang_cpm.csv")


if __name__ == "__main__":
    main()
