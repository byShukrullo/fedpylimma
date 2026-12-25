#!/usr/bin/env python3
"""
Simulation with known truth: false discovery rate (FDR) and power of

  pooled      limma-voom on all the samples in one client
  federated   the six-round protocol on K = 3 sites (same code, split data)
  meta        each site runs limma-voom alone; the per-site results are combined
              by fixed effect, random effects (DerSimonian-Laird) or Stouffer

Data. Negative binomial counts, 10,000 genes, 10% differentially expressed (half
up, half down). The biological coefficient of variation follows the simulation of
Law et al. (2014): (bcv0 + 1/sqrt(mu)) * sqrt(40 / chisq_40), per gene.

Design. samples per group {6, 20, 100} x site composition {balanced, size, strong,
onegroup} x site effect {no, yes}, `--reps` datasets per setting. Pooled and
federated are run with ~ group and with ~ group + site.

Every dataset has its own seed, derived from (SEED, setting number, replicate), so
one dataset can be regenerated without the others (see `simulate`).

Usage (from the repository root):
  PYTHONPATH=. python experiments/simulation/sim_fdr_power.py --outdir sim_out
"""
import argparse
import contextlib
import io
import itertools
import os
import time
from multiprocessing import Pool

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "1")

import numpy as np
import pandas as pd
from scipy import stats

from fedlimma_core import FedLimmaClient, bh_adjust, run_fedlimma

SEED = 20261225
ALPHA = 0.05
MIN_SITE_COUNT = 15
P = dict(
    n_genes=10_000, frac_de=0.10,
    log_abund_sd=2.0,            # sd of the natural log of the baseline abundance
    lib_low=5e6, lib_high=20e6,  # library sizes, log-uniform
    bcv0=0.4, bcv_df=40,         # 0.4: typical value for human samples
    lfc_shape=2.0, lfc_scale=0.5,  # |log2 FC| ~ Gamma, mean 1
    site_frac=0.4, site_sd=0.5,  # site effect: 40% of genes per site, sd in log2 units
)
# samples per site: (group A, group B)
COMPOSITIONS = {
    "balanced": {6: ([2, 2, 2], [2, 2, 2]),
                 20: ([7, 7, 6], [6, 7, 7]),
                 100: ([34, 33, 33], [33, 33, 34])},
    # sites of different size, same group ratio
    "size": {6: ([3, 2, 1], [3, 2, 1]),
             20: ([12, 6, 2], [12, 6, 2]),
             100: ([60, 30, 10], [60, 30, 10])},
    # group ratio reversed between the first and the last site
    "strong": {6: ([1, 2, 3], [3, 2, 1]),
               20: ([2, 6, 12], [12, 6, 2]),
               100: ([10, 30, 60], [60, 30, 10])},
    # the first site has no sample of group A
    "onegroup": {6: ([0, 3, 3], [2, 2, 2]),
                 20: ([0, 10, 10], [8, 6, 6]),
                 100: ([0, 50, 50], [40, 30, 30])},
}
SETTINGS = list(itertools.product((6, 20, 100), COMPOSITIONS, (False, True)))


def simulate(setting_id, rep):
    """Counts, group, site and true log2 fold change of one dataset."""
    n, comp, site_effect = SETTINGS[setting_id]
    rng = np.random.default_rng([SEED, setting_id, rep])
    G = P["n_genes"]
    n_a, n_b = COMPOSITIONS[comp][n]
    site = np.concatenate([np.repeat(np.arange(3), n_a), np.repeat(np.arange(3), n_b)])
    group = np.repeat([0, 1], n)

    abund = np.exp(rng.normal(0, P["log_abund_sd"], G))
    n_de = int(G * P["frac_de"])
    lfc = np.zeros(G)
    de = rng.choice(G, n_de, replace=False)
    size = rng.gamma(P["lfc_shape"], P["lfc_scale"], n_de)
    lfc[de] = size * np.where(np.arange(n_de) < n_de // 2, 1, -1)

    log2_rel = np.outer(lfc, group - 0.5)
    if site_effect:
        hit = rng.random((G, 3)) < P["site_frac"]
        shift = rng.normal(0, P["site_sd"], (G, 3)) * hit
        log2_rel += shift[:, site]
    rel = abund[:, None] * 2.0 ** log2_rel
    lib = np.exp(rng.uniform(np.log(P["lib_low"]), np.log(P["lib_high"]), 2 * n))
    mu = rel / rel.sum(axis=0) * lib

    bcv = (P["bcv0"] + 1 / np.sqrt(mu)) * np.sqrt(
        P["bcv_df"] / rng.chisquare(P["bcv_df"], G))[:, None]
    shape = 1 / bcv ** 2
    counts = rng.poisson(rng.gamma(shape, mu / shape))
    return counts, group, site, lfc


def cpm_filter(counts, group, site):
    """Round 1 as in the paper: each site reports how many samples reach CPM 1."""
    passing = np.zeros(len(counts), int)
    for k in np.unique(site):
        c = counts[:, site == k]
        passing += (c / c.sum(axis=0) * 1e6 >= 1).sum(axis=1)
    return passing >= np.bincount(group).min()


def fit(counts, group, site, with_site, split):
    """Run the core on one client (split=False) or on one client per site."""
    cols = {"intercept": np.ones(len(group)), "group": group}
    if with_site:
        for k in np.unique(site)[1:]:
            cols[f"site{k}"] = (site == k).astype(float)
    design = pd.DataFrame(cols)
    counts = pd.DataFrame(counts)
    parts = [site == k for k in np.unique(site)] if split else [np.ones(len(site), bool)]
    clients = [FedLimmaClient(counts.loc[:, m], design[m]) for m in parts]
    with contextlib.redirect_stdout(io.StringIO()):
        tab, server = run_fedlimma(clients, list(cols), contrast_idx=1, min_cpm=0)
    tab["se"] = np.sqrt(server.s2_post * server.unscaled_var[1])
    return tab.set_index("gene")


def site_results(counts, group, site):
    """
    limma-voom at each site that can estimate the contrast by itself. A gene with
    fewer than MIN_SITE_COUNT reads at a site is left out of the analysis of that
    site and is combined over the other sites.
    """
    G = len(counts)
    est, se, p, n_k, n_eff = [], [], [], [], []
    for k in np.unique(site):
        m = site == k
        na, nb = np.bincount(group[m], minlength=2)
        if na == 0 or nb == 0 or na + nb < 3:   # no contrast, or no residual df
            continue
        rows = np.flatnonzero(counts[:, m].sum(axis=1) >= MIN_SITE_COUNT)
        t = fit(counts[np.ix_(rows, m)], group[m], site[m], False, False)
        t = t.set_axis(rows).reindex(range(G))
        est.append(t["logFC"]); se.append(t["se"]); p.append(t["P.Value"])
        n_k.append(na + nb); n_eff.append(4 * na * nb / (na + nb))
    return map(np.array, (est, se, p, n_k, n_eff))


def meta(est, se, p, n_k, n_eff):
    """Combine the per-site results. Returns {method: (log2FC, p-value)}."""
    out = {}
    ok = np.isfinite(est) & np.isfinite(se)
    K = ok.sum(axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        w = np.where(ok, 1 / se ** 2, 0.0)
        y = np.where(ok, est, 0.0)
        sw = w.sum(axis=0)
        b = (w * y).sum(axis=0) / sw
        out["meta_fixed"] = (b, 2 * stats.norm.sf(np.abs(b) * np.sqrt(sw)))
        q = (w * (y - b) ** 2).sum(axis=0)
        c = sw - (w ** 2).sum(axis=0) / sw
        tau2 = np.where(K > 1, np.maximum(0, (q - (K - 1)) / c), 0.0)
        wr = np.where(ok, 1 / (se ** 2 + tau2), 0.0)
        br = (wr * y).sum(axis=0) / wr.sum(axis=0)
        out["meta_random"] = (br, 2 * stats.norm.sf(np.abs(br) * np.sqrt(wr.sum(axis=0))))
        z = np.where(ok, np.sign(y) * stats.norm.isf(np.where(ok, p, 1.0) / 2), 0.0)
        for name, size in (("stouffer_n", n_k), ("stouffer_neff", n_eff)):
            s = np.where(ok, np.sqrt(size)[:, None], 0.0)
            zc = (s * z).sum(axis=0) / np.sqrt((s ** 2).sum(axis=0))
            out[name] = (b, 2 * stats.norm.sf(np.abs(zc)))
    return out


def evaluate(b, p, lfc):
    """Error rates against the truth. Genes without a p-value count as not selected."""
    de = lfc != 0
    tested = np.isfinite(p)
    padj = np.full(len(p), np.nan)
    padj[tested] = bh_adjust(p[tested])
    sel = padj < ALPHA
    # power at the best threshold whose true false discovery proportion is <= ALPHA:
    # compares the rankings, independently of the calibration of the p-values
    order = np.argsort(np.where(tested, p, np.inf), kind="stable")[: tested.sum()]
    tp = np.cumsum(de[order])
    fine = np.flatnonzero(1 - tp / np.arange(1, len(tp) + 1) <= ALPHA)
    return sel, dict(
        n_tested=int(tested.sum()), n_de=int(de.sum()), selected=int(sel.sum()),
        fdp=(sel & ~de).sum() / max(sel.sum(), 1), power=(sel & de).sum() / de.sum(),
        power_true5=tp[fine[-1]] / de.sum() if len(fine) else 0.0,
        type1=(p[tested & ~de] < ALPHA).mean(),
        rmse=np.sqrt(np.nanmean((b - lfc) ** 2)))


def one(job):
    sid, rep = job
    n, comp, eff = SETTINGS[sid]
    counts, group, site, lfc = simulate(sid, rep)
    keep = cpm_filter(counts, group, site)
    counts, lfc = counts[keep], lfc[keep]
    res, exact = {}, []
    for tag, with_site in (("group", False), ("group+site", True)):
        pair = [fit(counts, group, site, with_site, s) for s in (False, True)]
        for name, t in zip(("pooled", "federated"), pair):
            t = t.reindex(range(len(counts)))
            res[f"{name} ~{tag}"] = (t["logFC"].values, t["P.Value"].values)
        a, f = pair
        exact.append(dict(
            design=tag,
            same_genes_tested=a.index.equals(f.index),
            max_d_logFC=np.abs(a["logFC"] - f["logFC"]).max(),
            max_d_t=np.abs(a["t"] - f["t"]).max(),
            max_d_padj=np.abs(a["adj.P.Val"] - f["adj.P.Val"]).max(),
            calls_differ=int(((a["adj.P.Val"] < ALPHA) != (f["adj.P.Val"] < ALPHA)).sum())))
    est, se, p, n_k, n_eff = site_results(counts, group, site)
    res.update(meta(est, se, p, n_k, n_eff))

    key = dict(n_per_group=n, composition=comp, site_effect=eff, rep=rep)
    rows = [dict(key, method=m, sites_used=len(n_k) if "~" not in m else 3,
                 **evaluate(b, pv, lfc)[1]) for m, (b, pv) in res.items()]
    return rows, [dict(key, **e) for e in exact]


def summarise(d):
    g = d.groupby(["n_per_group", "composition", "site_effect", "method"], sort=False)
    s = g.agg(reps=("fdp", "size"), sites_used=("sites_used", "first"),
              fdr=("fdp", "mean"), fdp_sd=("fdp", "std"),
              power=("power", "mean"), power_sd=("power", "std"),
              power_true5=("power_true5", "mean"), type1=("type1", "mean"),
              selected=("selected", "mean"), rmse=("rmse", "mean"))
    s.insert(4, "fdr_mcse", s["fdp_sd"] / np.sqrt(s["reps"]))
    s.insert(7, "power_mcse", s["power_sd"] / np.sqrt(s["reps"]))
    return s.reset_index()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=100)
    ap.add_argument("--jobs", type=int, default=os.cpu_count())
    ap.add_argument("--outdir", default="sim_out")
    a = ap.parse_args()
    os.makedirs(a.outdir, exist_ok=True)
    # the replicate varies slowest, so an interrupted run still covers every setting
    jobs = [(s, r) for r in range(a.reps) for s in range(len(SETTINGS))]
    rows, exact, t0 = [], [], time.time()
    with Pool(a.jobs) as pool:
        for i, (r, e) in enumerate(pool.imap(one, jobs), 1):
            rows += r
            exact += e
            if i % len(SETTINGS) == 0:
                print(f"{i}/{len(jobs)} datasets, {time.time() - t0:.0f} s", flush=True)
                if i % (10 * len(SETTINGS)) == 0 or i == len(jobs):
                    pd.DataFrame(rows).to_csv(f"{a.outdir}/per_dataset.csv", index=False)
                    pd.DataFrame(exact).to_csv(f"{a.outdir}/exactness.csv", index=False)
    summarise(pd.DataFrame(rows)).to_csv(f"{a.outdir}/summary.csv", index=False)


if __name__ == "__main__":
    main()
