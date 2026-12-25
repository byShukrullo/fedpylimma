#!/usr/bin/env python3
"""
Check the simulation's analyses against R on a few of its datasets: pooled
limma-voom against limma/edgeR, and the fixed and random effects against metafor.

  PYTHONPATH=. python experiments/simulation/check_vs_r.py --outdir check_out
Needs Rscript with limma, edgeR and metafor.
"""
import argparse
import os
import subprocess

import numpy as np
import pandas as pd

from sim_fdr_power import (ALPHA, SETTINGS, bh_adjust, cpm_filter, evaluate, fit,
                           meta, simulate, site_results)

ap = argparse.ArgumentParser()
ap.add_argument("--outdir", default="check_out")
ap.add_argument("--rscript", default="Rscript")
a = ap.parse_args()
os.makedirs(a.outdir, exist_ok=True)
here = os.path.dirname(os.path.abspath(__file__))
rows = []
for n, comp in ((6, "balanced"), (20, "strong"), (100, "onegroup")):
    sid = SETTINGS.index((n, comp, True))
    counts, group, site, lfc = simulate(sid, 0)
    keep = cpm_filter(counts, group, site)
    counts, lfc = counts[keep], lfc[keep]
    res = {}
    for tag, ws in (("group", False), ("group_site", True)):
        t = fit(counts, group, site, ws, True)   # federated run against pooled R
        res[tag] = (t["logFC"].values, t["P.Value"].values)
    est, se, p, n_k, n_eff = site_results(counts, group, site)
    m = meta(est, se, p, n_k, n_eff)
    res["meta_fixed"], res["meta_random"] = m["meta_fixed"], m["meta_random"]

    f = f"{a.outdir}/s{sid}"
    pd.DataFrame(counts).to_csv(f + "_counts.csv", index=False)
    pd.DataFrame(dict(group=group, site=site)).to_csv(f + "_meta.csv", index=False)
    pd.DataFrame(np.vstack([est, se]).T).to_csv(f + "_sites.csv", index=False)
    subprocess.run([a.rscript, f"{here}/check_vs_r.R", f], check=True)
    r = pd.read_csv(f + "_r.csv")
    for k, (b, pv) in res.items():
        rb, rp = r[k + "_b"].values, r[k + "_p"].values
        ok = np.isfinite(rp) & np.isfinite(pv)      # metafor: first 300 genes only
        row = dict(n_per_group=n, composition=comp, analysis=k, genes=int(ok.sum()),
                   max_d_logFC=np.abs(b - rb)[ok].max(),
                   max_d_log10p=np.abs(np.log10(pv[ok]) - np.log10(rp[ok])).max())
        if not k.startswith("meta"):
            row.update(selected=int((bh_adjust(pv) < ALPHA).sum()),
                       selected_R=int((bh_adjust(rp) < ALPHA).sum()))
            for tag, x in (("", (b, pv)), ("_R", (rb, rp))):
                e = evaluate(*x, lfc)[1]
                row["fdp" + tag], row["power" + tag] = e["fdp"], e["power"]
        rows.append(row)
d = pd.DataFrame(rows)
d.to_csv(f"{a.outdir}/check_vs_r.csv", index=False)
print(d.to_string())
