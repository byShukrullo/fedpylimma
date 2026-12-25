#!/usr/bin/env python3
"""
Collect the results of 02 and 03 (and of the Flower and fedlang-py runs, if
present) into summary tables:

  summary_exactness.csv    federated against pooled
  summary_vs_R.csv         this implementation against R limma-voom
  summary_batch_seeds.csv  batch-effect experiment, median and range over seeds
  summary_frameworks.csv   Flower and fedlang-py against the standalone run

Usage: python 04_summarize.py RESULTS_DIR
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(sys.argv[1])
RUNS = [r for r in ("bottomly-thesislabels_coverage", "bottomly_coverage", "bottomly_readcounts",
                    "brca_coverage", "brca_readcounts") if (ROOT / r / "exactness.csv").exists()]


def table(path):
    t = pd.read_csv(path)
    t["gene"] = t["gene"].astype(str)
    return t.set_index("gene")


def degs(t, lfc=0.0):
    return set(t.index[(t["adj.P.Val"] < 0.05) & (t["logFC"].abs() >= lfc)])


def agreement(r, py):
    py = py.loc[r.index]
    A, B = degs(r), degs(py)
    diff = py["logFC"] - r["logFC"]
    row = dict(genes=len(r), max_abs_dlogFC=diff.abs().max(), pearson_logfc=np.corrcoef(r["logFC"], py["logFC"])[0, 1],
               spearman_p=r["P.Value"].corr(py["P.Value"], method="spearman"),
               degs_R=len(A), degs_python=len(B), shared=len(A & B),
               only_R=len(A - B), only_python=len(B - A),
               f1=2 * len(A & B) / (len(A) + len(B)),
               degs_R_lfc1=len(degs(r, 1)), degs_python_lfc1=len(degs(py, 1)),
               bias=diff.mean(), limits_of_agreement=1.96 * diff.std())
    a, b = r["P.Value"].sort_values().index, py["P.Value"].sort_values().index
    for k in (10, 25, 50, 100, 500, 1000):
        row[f"top{k}"] = len(set(a[:k]) & set(b[:k])) / k
    return row


exact, vs_r, seeds = [], [], []
for run in RUNS:
    d = ROOT / run
    e = pd.read_csv(d / "exactness.csv")
    e.insert(0, "run", run)
    exact.append(e)
    for span, prefix in (("limma default", "R_limma"), ("0.5", "R_limma_span05")):
        vs_r.append(dict(run=run, design="group", R_span=span,
                         **agreement(table(d / f"{prefix}.csv"), table(d / "pooled.csv"))))
        for comp in ("balanced", "mild", "strong"):
            vs_r.append(dict(run=run, design=f"group+site, {comp}", R_span=span,
                             **agreement(table(d / f"{prefix}_{comp}_group_site.csv"),
                                         table(d / f"batched_{comp}_group_site_pooled.csv"))))
    parts = sorted(d.glob("batch_effect_seeds*.csv"))
    if parts:
        s = pd.concat(map(pd.read_csv, parts))
        assert not s.duplicated(["seed", "composition", "design"]).any()
        for (comp, design), g in s.groupby(["composition", "design"]):
            row = dict(run=run, composition=comp, design=design, seeds=len(g),
                       max_abs_dlogFC=g["max_abs_dlogFC"].max(),
                       same_degs_always=g["same_degs"].all())
            for col in ("degs", "precision", "recall", "pearson", "rmse"):
                row[f"{col}_median"] = g[col].median()
                row[f"{col}_min"], row[f"{col}_max"] = g[col].min(), g[col].max()
            seeds.append(row)

pd.concat(exact).to_csv(ROOT / "summary_exactness.csv", index=False)
pd.DataFrame(vs_r).to_csv(ROOT / "summary_vs_R.csv", index=False)
pd.DataFrame(seeds).to_csv(ROOT / "summary_batch_seeds.csv", index=False)

frameworks = []
for name in ("flower", "fedlang"):
    path = ROOT / "brca_readcounts" / f"{name}.csv"
    if path.exists():
        standalone = table(ROOT / "brca_readcounts" / "federated_3sites.csv")
        t = table(path).loc[standalone.index]
        A, B = degs(standalone), degs(t)
        frameworks.append(dict(framework=name, genes=len(t),
                               max_abs_dlogFC=(t["logFC"] - standalone["logFC"]).abs().max(),
                               degs=len(B), shared=len(A & B), same_degs=A == B))
if frameworks:
    pd.DataFrame(frameworks).to_csv(ROOT / "summary_frameworks.csv", index=False)
