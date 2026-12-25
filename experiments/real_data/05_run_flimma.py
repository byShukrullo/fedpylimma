#!/usr/bin/env python3
"""
Run Flimma on the matrices of 01_fetch_counts.R with the partitions of
02_run_experiments.py.

It calls evaluation/scr/run_flimma.py of https://github.com/ozolotareva/flimma
(commit e8b4280), the script the Flimma authors used for their evaluation,
without changes. That script runs the federated computation in one process and
does not apply the HyFed noise masking of the web tool.

Usage:
  python 05_run_flimma.py --flimma FLIMMA_CLONE --dataset brca \
      --data DATA_DIR --out RESULTS_DIR --work SCRATCH_DIR
"""
import argparse
import importlib
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import imbalance_experiment as imb

ex = importlib.import_module("02_run_experiments")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--flimma", required=True, type=Path)
    ap.add_argument("--dataset", required=True, choices=["brca", "bottomly"])
    ap.add_argument("--data", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--work", required=True, type=Path)
    args = ap.parse_args()

    counts, _, gi = ex.load(args.data, args.dataset, "readcounts")
    counts.index.name = None
    design = pd.DataFrame({"Treatment": gi, "Reference": 1 - gi}, index=counts.columns)
    partitions = {
        "pooled": np.zeros(len(gi), dtype=int),
        "stratified": ex.stratified_split(gi),
        "missing_group": imb.assign_sites(gi, [.6, .3, .1], 42, starve_site0=True),
    }
    evaluation = args.flimma.resolve() / "evaluation"
    env = dict(os.environ, PYTHONPATH=str(evaluation), MPLBACKEND="Agg")
    out = (args.out / f"{args.dataset}_readcounts").resolve()
    for name, site_of in partitions.items():
        work = (args.work / f"{args.dataset}_{name}").resolve()
        work.mkdir(parents=True, exist_ok=True)
        sites = [f"site{s + 1}" for s in range(site_of.max() + 1)]
        for s, site in enumerate(sites):
            counts.loc[:, site_of == s].to_csv(work / f"{site}.counts.tsv", sep="\t")
            design[site_of == s].to_csv(work / f"{site}.design.tsv", sep="\t")
        with open(work / "log.txt", "w") as log:
            subprocess.run([sys.executable, str(evaluation / "scr" / "run_flimma.py"),
                            "-i", str(work), "-o", str(work / "run"), "-c", *sites,
                            "-vars", "Treatment", "Reference", "-covars"],
                           env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
        table = pd.read_csv(work / "run.flimma_results.tsv", sep="\t", index_col=0)
        table = table.loc[counts.index.intersection(table.index)].rename_axis("gene")
        table.to_csv(out / f"flimma_{name}.csv")
        print(args.dataset, name, len(table), "genes,",
              int((table["adj.P.Val"] < 0.05).sum()), "DEGs", flush=True)


if __name__ == "__main__":
    main()
