#!/usr/bin/env python3
"""
Compare fedpylimma and Flimma on the same data and partitions.

Each tool is compared with its own one-site run (the measure of Table 3) and
with R limma-voom (the measure Flimma's authors report), at the default span
of voom() and at the span of 0.5 that both Python tools use.

Usage: python 07_compare_flimma.py RESULTS_DIR
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

RESULTS = Path(sys.argv[1])
FEDERATED = {"fedpylimma": {"stratified": "federated_3sites",
                            "missing_group": "federated_missing_group"},
             "Flimma": {"stratified": "flimma_stratified",
                        "missing_group": "flimma_missing_group"}}
POOLED = {"fedpylimma": "pooled", "Flimma": "flimma_pooled"}


def compare(a, b):
    b = b.loc[a.index]
    da, db = (set(t.index[t["adj.P.Val"] < 0.05]) for t in (a, b))
    d = (a["logFC"] - b["logFC"]).abs()
    return {"genes": len(a), "max_abs_dlogFC": d.max(), "genes_identical": int((d == 0).sum()),
            "max_abs_dt": (a["t"] - b["t"]).abs().max(),
            "max_abs_dp": (a["P.Value"] - b["P.Value"]).abs().max(),
            "pearson_logfc": np.corrcoef(a["logFC"], b["logFC"])[0, 1],
            "degs": len(da), "degs_target": len(db), "shared": len(da & db),
            "f1": 2 * len(da & db) / (len(da) + len(db))}


rows = []
for run in ("bottomly_readcounts", "brca_readcounts"):
    def load(name):
        return pd.read_csv(RESULTS / run / f"{name}.csv", index_col=0,
                           float_precision="round_trip")
    r = {"R, default span": load("R_limma"), "R, span 0.5": load("R_limma_span05")}
    for tool, files in FEDERATED.items():
        targets = {"own pooled run": load(POOLED[tool]), **r}
        for partition, name in files.items():
            for target, table in targets.items():
                rows.append({"run": run, "tool": tool, "partition": partition,
                             "compared_with": target, **compare(load(name), table)})
    for partition, name in FEDERATED["fedpylimma"].items():
        rows.append({"run": run, "tool": "fedpylimma", "partition": partition,
                     "compared_with": "Flimma",
                     **compare(load(name), load(FEDERATED["Flimma"][partition]))})
out = pd.DataFrame(rows)
out.to_csv(RESULTS / "summary_flimma.csv", index=False)
print(out.drop(columns="run").to_string())
