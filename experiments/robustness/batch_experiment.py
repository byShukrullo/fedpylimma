#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Robustness to batch effects: one run, with its figures.

Question: if every site leaves its own technical signature on the counts, does
the answer break, and does adding site columns to the design bring it back?

Reference (the truth): unperturbed counts, every sample in one client, ~ group.
The samples are then split across three sites and that split is HELD FIXED. Only
one thing changes: the strength of the site signature. At each strength, two
analyses are run:

    naive      ~ group                ignores the site
    adjusted   ~ group + site         with site indicator columns

Both are run federated and both are scored against the truth. At the strongest
level the federated and pooled fits are also compared at p = 4.

The zero-strength level does two jobs: it confirms the counts are untouched, and
it shows how much power the site columns cost when there is no batch effect at
all.

Usage:
  python batch_experiment.py --counts counts.txt --meta meta.txt \
      --group-col condition --reference Normal --treatment Tumor \
      --outdir batch_out

For a quick trial run, cut the gene count down first:
  ... --max-genes 2000 --outdir batch_try
"""
import argparse, os, sys, gc
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

try:
    from fedlimma_core import FedLimmaClient, run_fedlimma
except ImportError as e:
    sys.exit("could not import fedlimma_core: %s\n"
             "run this from the repository root with PYTHONPATH=." % e)

SURF, BLUE, RED = "#fcfcfb", "#1f77b4", "#d62728"
INK, MUTED, GRID, LINE = "#1a1a1a", "#6b6b6b", "#ececea", "#d8d8d6"

# site composition, held fixed: share of the first group, second group reversed
SPLIT = [0.50, 0.30, 0.20]

ALIASES = {
    "padj":  ["padj", "adj.P.Val", "adj_P_Val", "adj_pval", "adj_p", "FDR", "qvalue", "adjP"],
    "logfc": ["log2FoldChange", "logFC", "log2FC", "log2_fold_change", "coef", "beta"],
    "gene":  ["gene_id", "gene", "Gene", "genes", "id"],
}


def norm_table(df):
    df = df.reset_index()
    cols = {}
    for kind, names in ALIASES.items():
        for a in names:
            if a in df.columns:
                cols[kind] = a
                break
    if "logfc" not in cols or "padj" not in cols:
        sys.exit("unrecognised top_table columns: %s" % list(df.columns))
    g = cols.get("gene", df.columns[0])
    out = df[[g, cols["logfc"], cols["padj"]]].copy()
    out.columns = ["gene", "logfc", "padj"]
    out["gene"] = out["gene"].astype(str)
    return out.set_index("gene")


def assign_sites(gi, props, seed):
    """Same assignment logic as in imbalance_experiment.py."""
    rng = np.random.default_rng(seed)
    site_of = np.empty(len(gi), dtype=int)
    props = np.asarray(props, float)
    for li, lev in enumerate((0, 1)):
        idx = np.where(gi == lev)[0]
        rng.shuffle(idx)
        w = props if li == 1 else props[::-1]
        w = w / w.sum()
        cuts = (np.cumsum(w) * len(idx)).astype(int)[:-1]
        for s, chunk in enumerate(np.split(idx, cuts)):
            site_of[chunk] = s
    return site_of


def perturb(counts, site_of, frac, strength, seed):
    """
    Give each site its own technical signature: a random fraction `frac` of the
    genes has its counts at that site multiplied by 2**delta, with
    delta ~ N(0, strength).

    The signature is gene-specific, not sample-specific. That is why per-sample
    normalisation (UQ, TMM, CPM) cannot remove it: those apply one scalar per
    sample, whereas this distortion varies across genes.
    """
    if strength <= 0:
        return counts.copy()
    rng = np.random.default_rng(seed)
    M = counts.values.astype(np.float64).copy()
    ng = M.shape[0]
    for s in range(site_of.max() + 1):
        cols = np.where(site_of == s)[0]
        hit = rng.random(ng) < frac
        delta = rng.normal(0.0, strength, ng) * hit
        M[:, cols] *= (2.0 ** delta)[:, None]
    M = np.rint(M)
    np.clip(M, 0, None, out=M)
    return pd.DataFrame(M.astype(np.int64), index=counts.index,
                        columns=counts.columns)


def run(counts, design, cols, site_of, federated, label):
    # The client must be given EXACTLY these columns. run_fedlimma takes the
    # design width from the client's DataFrame rather than from `cols`, so a
    # four-column design cannot be passed to a two-column analysis.
    cols = list(cols)
    design = design[cols]
    if federated:
        clients = [FedLimmaClient(counts.iloc[:, np.where(site_of == s)[0]],
                                  design.iloc[np.where(site_of == s)[0]],
                                  name="site_%d" % (s + 1))
                   for s in range(site_of.max() + 1)]
    else:
        clients = [FedLimmaClient(counts, design, name="pooled")]
    print("   [%-26s] %d clients, p=%d" % (label, len(clients), len(cols)))
    res = run_fedlimma(clients, cols, contrast_idx=1,
                       min_count=0, min_total_count=0)
    return norm_table(res[0] if isinstance(res, tuple) else res)


LFC = 1.0   # set from --lfc in main()


def degset(t):
    ok = t["padj"].notna() & (t["padj"] < 0.05)
    if LFC > 0:
        ok &= t["logfc"].abs() >= LFC
    return set(t.index[ok])


def score(truth, test):
    """Against the truth: the called set and the fold-change accuracy."""
    g = truth.index.intersection(test.index)
    T, C = degset(truth.loc[g]), degset(test.loc[g])
    tp, fp, fn = len(T & C), len(C - T), len(T - C)
    prec = tp / len(C) if C else float("nan")
    rec = tp / len(T) if T else float("nan")
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else float("nan")
    x, y = truth.loc[g, "logfc"].values, test.loc[g, "logfc"].values
    return dict(x=x, y=y, genes=len(g), called=len(C), truth=len(T),
                tp=tp, fp=fp, fn=fn, prec=prec, rec=rec, f1=f1,
                r=float(np.corrcoef(x, y)[0, 1]),
                rmse=float(np.sqrt(((y - x) ** 2).mean())))


def tidy(ax, which="y"):
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color(LINE)
    ax.tick_params(length=0, colors=MUTED, labelsize=9.5)
    ax.grid(axis=which, color=GRID, linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)


def save(fig, outdir, stem):
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(outdir, stem + "." + ext),
                    dpi=200, facecolor=SURF)
    plt.close(fig)
    print("   %s.pdf / .png" % stem)


# --------------------------------------------------------------- 1. dose
def fig_dose(rows, outdir):
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.4))
    fig.patch.set_facecolor(SURF)
    x = np.arange(len(rows))
    xt = ["%g" % r["strength"] for r in rows]

    panels = [("prec", "precision",
               "(a)  Of the genes called, the share that are real"),
              ("rec", "recall",
               "(b)  Of the real genes, the share recovered")]

    lo = min(min(r[t][k] for r in rows for t in ("naive", "adjusted"))
             for k in ("prec", "rec"))
    for ax, (key, ylab, title) in zip(axes, panels):
        ax.set_facecolor(SURF)
        for tag, colour in (("naive", RED), ("adjusted", BLUE)):
            y = [r[tag][key] for r in rows]
            ax.plot(x, y, "-o", color=colour, linewidth=2.2, markersize=9,
                    zorder=4)
            ax.text(x[-1] + 0.09, y[-1], tag, color=colour, fontsize=10.5,
                    va="center", ha="left", fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(xt, fontsize=10, color=INK)
        ax.set_xlim(-0.25, len(rows) - 1 + 0.78)
        ax.set_xlabel("strength of the site signature\n"
                      "(sd of the $\\log_2$ shift)", fontsize=10, color=MUTED)
        ax.set_ylabel(ylab, fontsize=10.5, color=MUTED)
        ax.set_title(title, fontsize=11.5, color=INK, fontweight="bold",
                     pad=10, loc="left")
        ax.set_ylim(max(0.0, lo - 0.06), 1.03)
        tidy(ax)

    fig.subplots_adjust(left=0.065, right=0.975, top=0.87, bottom=0.235,
                        wspace=0.2)
    save(fig, outdir, "fig_batch_dose")


# ------------------------------------------------------------ 2. scatter
def fig_scatter(rows, outdir):
    hard = rows[-1]
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.9))
    fig.patch.set_facecolor(SURF)

    # both panels must share the same axis limits, otherwise the comparison
    # reads wrongly by eye
    lim = float(np.nanpercentile(np.abs(np.concatenate(
        [hard["naive"]["x"], hard["naive"]["y"],
         hard["adjusted"]["x"], hard["adjusted"]["y"]])), 99.5))

    for ax, (tag, colour, title) in zip(
            axes, (("naive", RED, "(a)  $\\sim$ group"),
                   ("adjusted", BLUE, "(b)  $\\sim$ group $+$ site"))):
        ax.set_facecolor(SURF)
        s = hard[tag]
        ax.plot([-lim, lim], [-lim, lim], color=INK, linewidth=1.3,
                linestyle=(0, (5, 4)), zorder=2)
        ax.scatter(s["x"], s["y"], s=4, alpha=0.20, color=colour,
                   linewidths=0, zorder=3, rasterized=True)
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)
        ax.set_aspect("equal", adjustable="box")
        ax.text(0.035, 0.96, "$r$ = %.4f\nRMSE = %.3f" % (s["r"], s["rmse"]),
                transform=ax.transAxes, va="top", fontsize=10, color=INK)
        ax.set_xlabel("truth, unperturbed counts", fontsize=10, color=MUTED)
        if tag == "naive":
            ax.set_ylabel("$\\log_2$ fold change with the site signature",
                          fontsize=10, color=MUTED)
        ax.set_title(title, fontsize=12, color=INK, fontweight="bold",
                     pad=10, loc="left")
        tidy(ax, which="both")

    fig.subplots_adjust(left=0.085, right=0.985, top=0.87, bottom=0.135,
                        wspace=0.16)
    save(fig, outdir, "fig_batch_scatter")


# -------------------------------------------------------------- 3. exact
def fig_exact(ex, outdir):
    fig, ax = plt.subplots(figsize=(5.4, 5.0))
    fig.patch.set_facecolor(SURF)
    ax.set_facecolor(SURF)
    lim = float(np.nanpercentile(np.abs(np.concatenate([ex["x"], ex["y"]])), 99.8))
    ax.plot([-lim, lim], [-lim, lim], color=INK, linewidth=1.3,
            linestyle=(0, (5, 4)), zorder=2)
    ax.scatter(ex["x"], ex["y"], s=4, alpha=0.25, color=BLUE, linewidths=0,
               zorder=3, rasterized=True)
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_aspect("equal", adjustable="box")
    ax.text(0.035, 0.96, "%s genes\n$r$ = %.8f\nmax $|\\Delta|$ = %.1e"
            % (format(ex["genes"], ","), ex["r"], ex["maxd"]),
            transform=ax.transAxes, va="top", fontsize=10, color=INK)
    ax.set_xlabel("pooled, $\\sim$ group $+$ site", fontsize=10, color=MUTED)
    ax.set_ylabel("federated across three sites, $\\sim$ group $+$ site",
                  fontsize=10, color=MUTED)
    ax.set_title("Still exact once the design carries site", fontsize=12,
                 color=INK, fontweight="bold", pad=10, loc="left")
    tidy(ax, which="both")
    fig.subplots_adjust(left=0.165, right=0.975, top=0.90, bottom=0.115)
    save(fig, outdir, "fig_batch_exact")


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--counts", required=True)
    ap.add_argument("--meta", required=True)
    ap.add_argument("--group-col", required=True)
    ap.add_argument("--reference", required=True)
    ap.add_argument("--treatment", required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--frac", type=float, default=0.4,
                    help="fraction of genes the signature touches")
    ap.add_argument("--strengths", default="0,0.75,1.5",
                    help="comma separated standard deviations of the log2 shift")
    ap.add_argument("--lfc", type=float, default=1.0,
                    help="|log2FC| threshold in the DEG definition, 0 = padj only")
    ap.add_argument("--max-genes", type=int, default=0,
                    help="cut the gene count for a quick trial, 0 = all genes")
    ap.add_argument("--outdir", default="batch_out")
    a = ap.parse_args()

    global LFC
    LFC = a.lfc
    strengths = [float(s) for s in a.strengths.split(",") if s.strip() != ""]
    os.makedirs(a.outdir, exist_ok=True)

    counts = pd.read_csv(a.counts, sep="\t", index_col=0)
    meta = pd.read_csv(a.meta, sep="\t", index_col=0)
    common = [c for c in counts.columns if c in meta.index]
    counts, meta = counts[common], meta.loc[common]
    g = meta[a.group_col].astype(str).values
    keep = np.isin(g, [a.reference, a.treatment])
    counts, g = counts.loc[:, keep], g[keep]
    gi = (g == a.treatment).astype(int)
    if a.max_genes and a.max_genes < counts.shape[0]:
        counts = counts.iloc[:a.max_genes]
        print("[note] first %d genes only, this is a trial run" % a.max_genes)
    print("[data] %s genes x %d samples  (%s=%d, %s=%d)"
          % (format(counts.shape[0], ","), counts.shape[1],
             a.reference, int((gi == 0).sum()), a.treatment, int((gi == 1).sum())))

    # the fixed split
    site_of = assign_sites(gi, SPLIT, a.seed)
    n_sites = site_of.max() + 1
    design = pd.DataFrame({"intercept": np.ones(len(gi), int), "group": gi},
                          index=counts.columns)
    for s in range(1, n_sites):
        design["site%d" % (s + 1)] = (site_of == s).astype(int)
    cols_naive = ["intercept", "group"]
    cols_adj = cols_naive + ["site%d" % (s + 1) for s in range(1, n_sites)]

    print("[split] " + " | ".join(
        "site %d: n=%d (%d/%d)"
        % (s + 1, int((site_of == s).sum()),
           int(((site_of == s) & (gi == 0)).sum()),
           int(((site_of == s) & (gi == 1)).sum()))
        for s in range(n_sites))
        + "   this split is the same at every strength")

    print("\n[truth] unperturbed counts, one client, ~ group")
    truth = run(counts, design, cols_naive, np.zeros(len(gi), int), False, "pooled truth")
    truth.to_csv(os.path.join(a.outdir, "truth.csv"))
    print("   truth: %s DEGs  (padj < 0.05%s)"
          % (format(len(degset(truth)), ","),
             (", |log2FC| >= %g" % LFC) if LFC > 0 else ""))

    rows, ex = [], None
    for si, st in enumerate(strengths):
        print("\n[strength %g] site signature, on %.0f%% of the genes" % (st, a.frac * 100))
        pc = perturb(counts, site_of, a.frac, st, a.seed + 1000 + si)
        nav = run(pc, design, cols_naive, site_of, True, "naive  ~ group")
        adj = run(pc, design, cols_adj, site_of, True, "adjusted  ~ group + site")
        nav.to_csv(os.path.join(a.outdir, "naive_%g.csv" % st))
        adj.to_csv(os.path.join(a.outdir, "adjusted_%g.csv" % st))
        row = dict(strength=st, naive=score(truth, nav), adjusted=score(truth, adj))
        rows.append(row)
        print("   naive     F1 %.4f   precision %.4f   recall %.4f   FP %s"
              % (row["naive"]["f1"], row["naive"]["prec"], row["naive"]["rec"],
                 format(row["naive"]["fp"], ",")))
        print("   adjusted  F1 %.4f   precision %.4f   recall %.4f   FP %s"
              % (row["adjusted"]["f1"], row["adjusted"]["prec"],
                 row["adjusted"]["rec"], format(row["adjusted"]["fp"], ",")))

        if si == len(strengths) - 1:
            print("   [exactness] pooled fit with the same design")
            pool = run(pc, design, cols_adj, np.zeros(len(gi), int), False,
                       "pooled  ~ group + site")
            pool.to_csv(os.path.join(a.outdir, "pooled_adjusted_%g.csv" % st))
            gg = pool.index.intersection(adj.index)
            xx, yy = pool.loc[gg, "logfc"].values, adj.loc[gg, "logfc"].values
            ex = dict(x=xx, y=yy, genes=len(gg),
                      r=float(np.corrcoef(xx, yy)[0, 1]),
                      maxd=float(np.abs(yy - xx).max()))
            print("      max |d| = %.2e   r = %.8f" % (ex["maxd"], ex["r"]))
        del pc
        gc.collect()

    print("\n" + "=" * 92)
    print("ROBUSTNESS TO BATCH EFFECTS: everything scored against the unperturbed truth")
    print("=" * 92)
    print("%-10s %-10s %8s %9s %8s %8s %8s %8s %7s" %
          ("strength", "design", "F1", "precision", "recall", "called",
           "FP", "FN", "r"))
    print("-" * 92)
    for r in rows:
        for tag, lab in (("naive", "~ group"), ("adjusted", "~ group + site")):
            s = r[tag]
            print("%-10g %-10s %8.4f %9.4f %8.4f %8s %8s %8s %7.4f"
                  % (r["strength"], lab, s["f1"], s["prec"], s["rec"],
                     format(s["called"], ","), format(s["fp"], ","),
                     format(s["fn"], ","), s["r"]))
    print("-" * 92)
    print("truth: %s DEGs" % format(rows[0]["naive"]["truth"], ","))
    if ex:
        print("federated versus pooled at p=%d: max |d| = %.2e"
              % (len(cols_adj), ex["maxd"]))

    pd.DataFrame([{"strength": r["strength"], "design": lab,
                   "f1": r[t]["f1"], "precision": r[t]["prec"],
                   "recall": r[t]["rec"], "called": r[t]["called"],
                   "true_positives": r[t]["tp"], "false_positives": r[t]["fp"],
                   "false_negatives": r[t]["fn"], "pearson_r": r[t]["r"],
                   "rmse_logfc": r[t]["rmse"], "truth_degs": r[t]["truth"]}
                  for r in rows
                  for t, lab in (("naive", "~ group"),
                                 ("adjusted", "~ group + site"))]).to_csv(
        os.path.join(a.outdir, "batch_summary.csv"), index=False)

    print("\nfigures:")
    fig_dose(rows, a.outdir)
    fig_scatter(rows, a.outdir)
    if ex:
        fig_exact(ex, a.outdir)
    print("   batch_summary.csv")
    print("\neverything written to %s/" % a.outdir)


if __name__ == "__main__":
    main()
