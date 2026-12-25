#!/usr/bin/env python3
"""
Pairwise comparisons in the two multi-group datasets (Sheridan, Fu).

Each comparison uses the samples of its two groups only. They are split among
as many clients as there are samples per group, so every client holds one
sample of each group: three clients for Sheridan, two for Fu. The input is
the unfiltered matrix, so all six rounds are run, including the gene filter.

Run 09_fetch_mammary.R first and 11_multigroup_limma.R afterwards; then run
this script again with --summarize.

Usage: python 10_run_multigroup.py DATA_DIR RESULTS_DIR [--summarize]
"""
import argparse
import contextlib
import io
from pathlib import Path

import numpy as np
import pandas as pd

from fedlimma_core import FedLimmaClient, run_fedlimma

COLS = ["intercept", "group"]
COMPARISONS = [  # dataset, reference, treatment, clients
    ("sheridan", "Basal", "LP", 3),
    ("sheridan", "Basal", "ML", 3),
    ("sheridan", "LP", "ML", 3),
    ("fu", "Basal.Virgin", "Basal.Lactating", 2),
    ("fu", "Luminal.Virgin", "Luminal.Lactating", 2),
    ("fu", "Basal.Virgin", "Luminal.Virgin", 2),
]


def fit(counts, design, site_of):
    clients = [FedLimmaClient(counts.loc[:, site_of == s], design.loc[site_of == s])
               for s in np.unique(site_of)]
    with contextlib.redirect_stdout(io.StringIO()):
        table, _ = run_fedlimma(clients, COLS)
    return table.set_index("gene")


def degs(table):
    return set(table.index[table["adj.P.Val"] < 0.05])


def f1(a, b):
    return 2 * len(a & b) / (len(a) + len(b))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data", type=Path)
    ap.add_argument("results", type=Path)
    ap.add_argument("--summarize", action="store_true",
                    help="compare the saved tables with those of R")
    args = ap.parse_args()
    out = args.results / "multigroup"
    out.mkdir(parents=True, exist_ok=True)

    rows = []
    for dataset, ref, trt, k in COMPARISONS:
        name = f"{dataset}_{ref}_vs_{trt}"
        if args.summarize:
            pooled, fed, r, r05 = (pd.read_csv(out / f"{name}_{x}.csv", index_col="gene")
                                   for x in ("pooled", "federated", "R", "R_span05"))
            same_genes = list(pooled.index) == list(fed.index)
            assert set(r.index) == set(pooled.index)   # filter applied in R
            r = r.loc[pooled.index]
            rows.append(dict(
                dataset=dataset, reference=ref, treatment=trt, clients=k, genes=len(pooled),
                same_genes_as_pooled=same_genes,
                max_abs_dlogFC_pooled=(pooled["logFC"] - fed["logFC"]).abs().max(),
                same_degs_as_pooled=degs(pooled) == degs(fed),
                degs_federated=len(degs(fed)), degs_R=len(degs(r)),
                shared=len(degs(fed) & degs(r)), F1=f1(degs(fed), degs(r)),
                pearson_logFC=np.corrcoef(fed["logFC"], r["logFC"])[0, 1],
                rmse_logFC=np.sqrt(((fed["logFC"] - r["logFC"]) ** 2).mean()),
                degs_R_span05=len(degs(r05)), F1_span05=f1(degs(fed), degs(r05))))
            continue
        counts = pd.read_csv(args.data / f"{dataset}_readcounts.txt",
                             sep="\t", index_col=0)
        meta = pd.read_csv(args.data / f"{dataset}_metadata.txt", sep="\t", index_col=0)
        g = meta.loc[counts.columns, "group"]
        counts, g = counts.loc[:, g.isin([ref, trt])], g[g.isin([ref, trt])]
        design = pd.DataFrame({"intercept": 1, "group": (g == trt).astype(int)})
        site_of = g.groupby(g).cumcount().to_numpy()   # one sample per group and client
        assert site_of.max() + 1 == k
        fit(counts, design, np.zeros(len(g))).to_csv(out / f"{name}_pooled.csv")
        fit(counts, design, site_of).to_csv(out / f"{name}_federated.csv")
    if args.summarize:
        table = pd.DataFrame(rows)
        table.to_csv(args.results / "summary_multigroup.csv", index=False)
        print(table.T.to_string())


if __name__ == "__main__":
    main()
