#!/usr/bin/env python3
"""
Federated against pooled runs on one filtered matrix (Tables 3 and 4 of the
manuscript, plus the split in which one site holds a single group).

batch_effect_experiment.py and experiments/robustness/imbalance_experiment.py
have to be importable (see run_all.sh); their splitting and perturbation functions are reused here
so that the same seeds give the same partitions as in the thesis.

Usage:
  python 02_run_experiments.py --dataset brca --scale readcounts \
      --data DATA_DIR --out RESULTS_DIR [--seeds 42]
"""
import argparse
import contextlib
import io
import json
from pathlib import Path

import numpy as np
import pandas as pd

import batch_effect_experiment as be
import imbalance_experiment as imb
from fedlimma_core import FedLimmaClient, run_fedlimma

DATASETS = {
    "brca": dict(group_col="condition", reference="Normal", treatment="Tumor"),
    "bottomly": dict(group_col="strain", reference="B6", treatment="D2"),
    # labels used in the thesis, wrong for 8 samples; only to reproduce its numbers
    "bottomly-thesislabels": dict(group_col="strain_thesis", reference="B6", treatment="D2"),
}
COMPOSITIONS = {
    "balanced": [0.34, 0.33, 0.33],
    "mild": [0.5, 0.3, 0.2],
    "strong": [0.6, 0.3, 0.1],
}


def load(data, dataset, scale):
    cfg = DATASETS[dataset]
    dataset = dataset.split("-")[0]
    counts = pd.read_csv(data / f"{dataset}_{scale}_cpmfilt.txt", sep="\t", index_col=0)
    meta = pd.read_csv(data / f"{dataset}_metadata.txt", sep="\t", index_col=0)
    g = meta.loc[counts.columns, cfg["group_col"]].astype(str).values
    return counts, g, (g == cfg["treatment"]).astype(int)


def stratified_split(gi, n_clients=3, seed=42):
    """Same partition as split_clients() in run_real_dataset.py."""
    rng = np.random.default_rng(seed)
    site_of = np.empty(len(gi), dtype=int)
    for level in np.unique(gi):
        idx = np.where(gi == level)[0]
        rng.shuffle(idx)
        for s, chunk in enumerate(np.array_split(idx, n_clients)):
            site_of[chunk] = s
    return site_of


def fit(counts, design, site_of=None):
    """One run; site_of=None puts every sample in a single client."""
    if site_of is None:
        clients = [FedLimmaClient(counts, design)]
    else:
        clients = [FedLimmaClient(counts.iloc[:, site_of == s], design.iloc[site_of == s])
                   for s in range(site_of.max() + 1)]
    with contextlib.redirect_stdout(io.StringIO()):
        table, server = run_fedlimma(clients, list(design.columns), contrast_idx=1,
                                     min_cpm=0)
    return table.set_index("gene"), server


def exactness(pooled, fed):
    a, b = pooled, fed.loc[pooled.index]
    d = (a["logFC"] - b["logFC"]).abs()
    da, db = (set(t.index[t["adj.P.Val"] < 0.05]) for t in (a, b))
    return dict(genes=len(a), max_abs_dlogFC=d.max(), genes_identical=int((d == 0).sum()),
                max_abs_dt=(a["t"] - b["t"]).abs().max(),
                max_abs_dp=(a["P.Value"] - b["P.Value"]).abs().max(),
                degs_pooled=len(da), degs_federated=len(db), same_degs=da == db)


def recovery(reference, table):
    x, y = reference["logFC"], table.loc[reference.index, "logFC"]
    A, B = (set(t.index[t["adj.P.Val"] < 0.05]) for t in (reference, table))
    hit = len(A & B)
    return dict(degs=len(B), degs_reference=len(A), shared=hit,
                precision=hit / len(B) if B else np.nan, recall=hit / len(A),
                pearson=np.corrcoef(x, y)[0, 1], rmse=np.sqrt(((x - y) ** 2).mean()))


def sizes(site_of, gi):
    return " ".join(f"{((site_of == s) & (gi == 0)).sum()}/{((site_of == s) & (gi == 1)).sum()}"
                    for s in range(site_of.max() + 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=DATASETS)
    ap.add_argument("--scale", required=True)
    ap.add_argument("--data", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--seeds", type=int, nargs="+", default=[42],
                    help="seeds of the batch-effect experiment (partition and shifts)")
    ap.add_argument("--batch-sd", type=float, default=0.8,
                    help="SD of the site shift, natural-log scale")
    ap.add_argument("--batch-frac", type=float, default=0.4)
    ap.add_argument("--only-batch", action="store_true")
    ap.add_argument("--tag", default="", help="suffix of the batch table, for parallel runs")
    args = ap.parse_args()

    out = args.out / f"{args.dataset}_{args.scale}"
    out.mkdir(parents=True, exist_ok=True)
    counts, g, gi = load(args.data, args.dataset, args.scale)
    base = pd.DataFrame({"intercept": 1, "group": gi}, index=counts.columns)
    pooled, server = fit(counts, base)

    if not args.only_batch:
        pooled.to_csv(out / "pooled.csv")
        rows = []
        site_of = stratified_split(gi)
        fed, _ = fit(counts, base, site_of)
        fed.to_csv(out / "federated_3sites.csv")
        rows.append(dict(split="stratified", sites_ref_trt=sizes(site_of, gi), min_local_rank=2,
                         **exactness(pooled, fed)))
        for name, props, starve in [("equal", [.34, .33, .33], False),
                                    ("moderate", [.5, .3, .2], False),
                                    ("severe", [.6, .3, .1], False),
                                    ("one site without reference group", [.6, .3, .1], True)]:
            site_of = imb.assign_sites(gi, props, 42, starve_site0=starve)
            ranks, _ = imb.local_ranks(base, site_of, list(base.columns))
            fed, _ = fit(counts, base, site_of)
            if starve:
                fed.to_csv(out / "federated_missing_group.csv")
            rows.append(dict(split=name, sites_ref_trt=sizes(site_of, gi),
                             min_local_rank=min(r for _, r in ranks), **exactness(pooled, fed)))
        pd.DataFrame(rows).to_csv(out / "exactness.csv", index=False)
        (out / "pooled_info.json").write_text(json.dumps(dict(
            genes=len(pooled), samples=len(gi), degs=int((pooled["adj.P.Val"] < 0.05).sum()),
            degs_lfc1=int(((pooled["adj.P.Val"] < 0.05) & (pooled["logFC"].abs() >= 1)).sum()),
            median_library=float(counts.sum().median()), df_prior=float(server.df_prior),
            s2_prior=float(server.s2_prior)), indent=2))

    rows = []
    for seed in args.seeds:
        for comp, props in COMPOSITIONS.items():
            site_of = be.assign_sites(g, props, seed)
            batched, touched = be.inject_batch(counts, site_of, args.batch_frac,
                                               args.batch_sd, seed)
            adjusted = base.copy()
            for s in (1, 2):
                adjusted[f"site_{s + 1}"] = (site_of == s).astype(int)
            if seed == 42 and not args.only_batch:
                batched.astype(np.int64).to_csv(out / f"batched_{comp}.txt", sep="\t")
                pd.DataFrame({"sample": counts.columns, "group": gi, "site": site_of + 1}
                             ).to_csv(out / f"batched_{comp}_sites.csv", index=False)
            for label, design in (("group", base), ("group+site", adjusted)):
                p, _ = fit(batched, design)
                f, _ = fit(batched, design, site_of)
                if seed == 42 and not args.only_batch:
                    p.to_csv(out / f"batched_{comp}_{label.replace('+', '_')}_pooled.csv")
                e = exactness(p, f)
                rows.append(dict(seed=seed, composition=comp, design=label,
                                 sites_ref_trt=sizes(site_of, gi), genes_affected=int(touched),
                                 **recovery(pooled, f), max_abs_dlogFC=e["max_abs_dlogFC"],
                                 same_degs=e["same_degs"]))
        pd.DataFrame(rows).to_csv(out / f"batch_effect{args.tag}.csv", index=False)


if __name__ == "__main__":
    main()
