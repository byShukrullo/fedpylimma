"""
run_fedlimma_fedlang_brca_full.py
==================================
Runs the fedlang-py port of fedpylimma on the full TCGA-BRCA cohort,
every sample rather than the 200 the R baseline selects, split across
three clients. This is the configuration the standalone and Flower runs
use, so it is the one their numbers are comparable to.

Counts:   brca_counts_cpmfilt.txt
Baseline: brca_limma_UQ_cpmfilt.csv
Writes:   brca_fedlang_full.csv

Usage, from the repository root, with fedlangpy installed in the active
environment:
  PYTHONPATH=. python orchestration/fedlang/run_fedlimma_fedlang_brca_full.py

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

    # all samples, matching Standalone / Flower

    present = [c for c in counts.columns if c in g.index]

    counts = counts[present]

    g = g.loc[present]

    print(f"  samples: {len(present)}")
    # 3-client stratified split
    normal = g[g == "Normal"].index.tolist()
    tumor  = g[g == "Tumor"].index.tolist()
    def _chunk(lst, k):
        n = len(lst); b = n // k; r = n % k; out = []; i = 0
        for j in range(k):
            sz = b + (1 if j < r else 0)
            out.append(lst[i:i+sz]); i += sz
        return out
    nc, tc = _chunk(normal, 3), _chunk(tumor, 3)
    clients = {f"client{j+1}": nc[j] + tc[j] for j in range(3)}
    for _k, _v in clients.items():
        print(f"  {_k}: {len(_v)} samples")
    return counts, g, clients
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
        base = pd.read_csv(f"{RESULTS}/brca_limma_UQ_cpmfilt.csv")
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

    table.to_csv("brca_fedlang_full.csv", index=False)
    print("\n[saved] brca_fedlang_full.csv")


if __name__ == "__main__":
    main()
