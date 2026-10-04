#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
imbalance_experiment.py saqlab qo'ygan CSV lardan rasmlarni qayta chizadi.
Federativ runlar QAYTA yurgizilmaydi, shuning uchun bir necha sekund ishlaydi.

Uchta rasm chiqaradi, taqdimotga yoqqanini tanlasa bo'ladi:

  fig_sites   dizayn: bir xil ma'lumot to'rt xil bo'linishda, sayt tarkibi
              va har bir saytning lokal rangi bilan
  fig_exact   natija: eng og'ir bo'linish uchun pooled va federativ
              logFC ning bir biriga tushishi, yonida har bir bo'linishning
              eng katta chetlanishi
  fig_one     bitta panel, joy tig'iz slayd uchun: faqat chetlanish

Ishlatish, ~/fedlimma ichida turib:

  python plot_imbalance.py \
      --counts /Users/shukrullofoziljonov/federated-dea-comparison/data/brca_counts_cpmfilt.txt \
      --meta   /Users/shukrullofoziljonov/federated-dea-comparison/data/brca_metadata.txt \
      --group-col condition --reference Normal --treatment Tumor \
      --outdir imbalance_out

counts fayli faqat ustun nomlari uchun o'qiladi, sanoqlar yuklanmaydi.
Seed imbalance_experiment.py dagi bilan bir xil bo'lishi kerak, odatda 42.
"""
import argparse, os, sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SURF, BLUE, RED = "#fcfcfb", "#1f77b4", "#d62728"
INK, MUTED, GRID, LINE = "#1a1a1a", "#6b6b6b", "#ececea", "#d8d8d6"

CONFIGS = [
    ("equal",              [0.34, 0.33, 0.33], False),
    ("moderate",           [0.50, 0.30, 0.20], False),
    ("severe",             [0.60, 0.30, 0.10], False),
    ("one group\nmissing", [0.60, 0.30, 0.10], True),
]

ALIAS_FC   = ["logfc", "log2FoldChange", "logFC", "log2FC", "coef", "beta"]
ALIAS_PADJ = ["padj", "adj.P.Val", "adj_P_Val", "adj_pval", "FDR", "qvalue"]


# ------------------------------------------------------------------ o'qish
def load(path):
    df = pd.read_csv(path)
    cols = {}
    for key, names in (("logfc", ALIAS_FC), ("padj", ALIAS_PADJ)):
        for a in names:
            if a in df.columns:
                cols[key] = a
                break
    if "logfc" not in cols or "padj" not in cols:
        sys.exit("ustunlar tanilmadi: %s  ->  %s" % (path, list(df.columns)))
    out = df[[df.columns[0], cols["logfc"], cols["padj"]]].copy()
    out.columns = ["gene", "logfc", "padj"]
    out["gene"] = out["gene"].astype(str)
    return out.set_index("gene")


def assign_sites(gi, props, seed, starve_site0=False):
    """imbalance_experiment.py dagi bilan bir xil, aynan takrorlanadi."""
    rng = np.random.default_rng(seed)
    site_of = np.empty(len(gi), dtype=int)
    props = np.asarray(props, float)
    for li, lev in enumerate((0, 1)):
        idx = np.where(gi == lev)[0]
        rng.shuffle(idx)
        w = props if li == 1 else props[::-1]
        if starve_site0 and li == 0:
            w = np.array([0.0, 0.5, 0.5])
        w = w / w.sum()
        cuts = (np.cumsum(w) * len(idx)).astype(int)[:-1]
        for s, chunk in enumerate(np.split(idx, cuts)):
            site_of[chunk] = s
    return site_of


def local_ranks(X, site_of):
    out = []
    for s in range(site_of.max() + 1):
        Xk = X[site_of == s]
        out.append(int(np.linalg.matrix_rank(Xk.T @ Xk)))
    return out


def degset(t):
    return set(t.index[t["padj"].notna() & (t["padj"] < 0.05)])


def compare(ref, test):
    g = ref.index.intersection(test.index)
    x, y = ref.loc[g, "logfc"].values, test.loc[g, "logfc"].values
    A, B = degset(ref.loc[g]), degset(test.loc[g])
    i, u = len(A & B), len(A | B)
    return dict(genes=len(g), x=x, y=y,
                maxd=float(np.abs(y - x).max()),
                medd=float(np.median(np.abs(y - x))),
                r=float(np.corrcoef(x, y)[0, 1]),
                jac=(i / u if u else float("nan")),
                degs_ref=len(A), degs=len(B), shared=i)


def tidy(ax, yonly=True):
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color(LINE)
    ax.tick_params(length=0, colors=MUTED, labelsize=9.5)
    ax.grid(axis="y" if yonly else "both", color=GRID, linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)


def save(fig, outdir, stem):
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(outdir, stem + "." + ext),
                    dpi=200, facecolor=SURF)
    plt.close(fig)
    print("   %s.pdf / .png" % stem)


# ------------------------------------------------------------- 1. fig_sites
def fig_sites(rows, outdir):
    fig, ax = plt.subplots(figsize=(10.8, 5.0))
    fig.patch.set_facecolor(SURF)
    ax.set_facecolor(SURF)

    x = np.arange(len(rows))
    w = 0.25
    tallest = max(max(c + t for c, t in r["sites"]) for r in rows)
    gap = tallest * 0.012

    for s in range(3):
        ctrl = np.array([r["sites"][s][0] for r in rows], float)
        trt = np.array([r["sites"][s][1] for r in rows], float)
        ax.bar(x + (s - 1) * w, ctrl, width=w * 0.88, color=BLUE, zorder=3)
        ax.bar(x + (s - 1) * w, trt, width=w * 0.88, bottom=ctrl + gap,
               color=RED, zorder=3)
        for xi, r in enumerate(rows):
            n = r["sites"][s][0] + r["sites"][s][1]
            ax.text(xi + (s - 1) * w, n + gap * 3, "%d" % n, ha="center",
                    va="bottom", fontsize=8.5, color=INK)
            rk = r["ranks"][s]
            ax.text(xi + (s - 1) * w, -tallest * 0.045,
                    "%d/%d" % (rk, r["p"]), ha="center", va="top",
                    fontsize=8.5, color=(RED if rk < r["p"] else MUTED),
                    fontweight=("bold" if rk < r["p"] else "normal"))

    for xi, r in enumerate(rows):
        ax.text(xi, tallest * 1.13, "largest / smallest  %.1f$\\times$" % r["ratio"],
                ha="center", va="bottom", fontsize=10.5, color=INK,
                fontweight="bold")

    ax.set_ylim(0, tallest * 1.28)
    ax.set_xlim(-0.55, len(rows) - 0.45)
    ax.set_xticks(x)
    ax.set_xticklabels([r["name"].replace("\n", " ") for r in rows],
                       fontsize=11, color=INK)
    ax.tick_params(axis="x", pad=26)
    ax.set_ylabel("samples at the site", fontsize=10, color=MUTED)
    ax.set_title("The same %s samples, split across three sites four ways"
                 % format(rows[0]["n_total"], ","),
                 fontsize=12.5, color=INK, fontweight="bold", pad=10, loc="left")

    h = [plt.Rectangle((0, 0), 1, 1, color=BLUE),
         plt.Rectangle((0, 0), 1, 1, color=RED)]
    fig.legend(h, [rows[0]["ref_name"], rows[0]["trt_name"]], frameon=False,
               ncol=2, fontsize=10.5, loc="upper right",
               bbox_to_anchor=(0.988, 0.985), handlelength=1.0,
               handleheight=1.0, labelcolor=INK)
    tidy(ax)
    ax.spines["left"].set_visible(False)

    fig.text(0.072, 0.028,
             "figures under each bar: rank of that site's own information matrix, "
             "out of %d. Red means the site cannot fit the model on its own."
             % rows[0]["p"], fontsize=9, color=MUTED, ha="left")
    fig.subplots_adjust(left=0.072, right=0.988, top=0.865, bottom=0.185)
    save(fig, outdir, "fig_sites")


# ------------------------------------------------------------- 2. fig_exact
def fig_exact(rows, outdir):
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.5),
                             gridspec_kw={"width_ratios": [1.0, 1.18]})
    fig.patch.set_facecolor(SURF)

    # (a) eng og'ir bo'linish uchun bir biriga tushish
    hard = rows[-1]
    ax = axes[0]
    ax.set_facecolor(SURF)
    c = hard["cmp"]
    lim = float(np.nanpercentile(np.abs(np.concatenate([c["x"], c["y"]])), 99.8))
    ax.plot([-lim, lim], [-lim, lim], color=INK, linewidth=1.4,
            linestyle=(0, (5, 4)), zorder=2)
    ax.scatter(c["x"], c["y"], s=4, alpha=0.25, color=BLUE, linewidths=0,
               zorder=3, rasterized=True)
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("pooled, all samples in one place", fontsize=10, color=MUTED)
    ax.set_ylabel("federated across three sites\n(%s)"
                  % hard["name"].replace("\n", " "), fontsize=10, color=MUTED)
    ax.set_title("(a)  Every gene lands on the line", fontsize=12, color=INK,
                 fontweight="bold", pad=10, loc="left")
    ax.text(0.035, 0.955,
            "%s genes\n$r$ = %.8f\nmax $|\\Delta|$ = %.1e"
            % (format(c["genes"], ","), c["r"], c["maxd"]),
            transform=ax.transAxes, va="top", fontsize=9.5, color=INK)
    tidy(ax, yonly=False)

    # (b) har bir bo'linishning eng katta chetlanishi
    ax = axes[1]
    ax.set_facecolor(SURF)
    x = np.arange(len(rows))
    eps = 2.220446049250313e-16
    maxd = np.array([max(r["cmp"]["maxd"], eps / 3) for r in rows])

    ax.plot(x, maxd, "-o", color=BLUE, linewidth=2.2, markersize=11, zorder=4)
    for xi, r in enumerate(rows):
        ax.text(xi, maxd[xi] * 4.0, "%s DEGs\nJaccard %.4f"
                % (format(r["cmp"]["degs"], ","), r["cmp"]["jac"]),
                ha="center", va="bottom", fontsize=9, color=INK)
    ax.set_yscale("log")
    ax.set_ylim(eps / 2, 10)
    ax.set_xlim(-0.55, len(rows) - 0.45)
    ax.set_xticks(x)
    ax.set_xticklabels(["%s\n%.1f$\\times$" % (r["name"].replace("\n", " "),
                                               r["ratio"]) for r in rows],
                       fontsize=10, color=INK)
    ax.set_ylabel("largest difference from the pooled run\n($\\log_2$ fold change)",
                  fontsize=10, color=MUTED)
    ax.set_title("(b)  Imbalance does not move the answer", fontsize=12,
                 color=INK, fontweight="bold", pad=10, loc="left")
    tidy(ax)

    fig.subplots_adjust(left=0.075, right=0.985, top=0.87, bottom=0.175,
                        wspace=0.28)
    save(fig, outdir, "fig_exact")


# --------------------------------------------------------------- 3. fig_one
def fig_one(rows, outdir):
    fig, ax = plt.subplots(figsize=(9.6, 4.4))
    fig.patch.set_facecolor(SURF)
    ax.set_facecolor(SURF)

    x = np.arange(len(rows))
    eps = 2.220446049250313e-16
    maxd = np.array([max(r["cmp"]["maxd"], eps / 3) for r in rows])

    ax.plot(x, maxd, "-o", color=BLUE, linewidth=2.4, markersize=12, zorder=4)
    for xi, r in enumerate(rows):
        ax.text(xi, maxd[xi] * 4.2, "%s genes called\nJaccard %.4f"
                % (format(r["cmp"]["degs"], ","), r["cmp"]["jac"]),
                ha="center", va="bottom", fontsize=9.5, color=INK)

    ax.set_yscale("log")
    ax.set_ylim(eps / 2, 10)
    ax.set_xlim(-0.55, len(rows) - 0.45)
    ax.set_xticks(x)
    ax.set_xticklabels(["%s\nlargest / smallest  %.1f$\\times$"
                        % (r["name"].replace("\n", " "), r["ratio"])
                        for r in rows], fontsize=10, color=INK)
    ax.set_ylabel("largest difference from the pooled run\n($\\log_2$ fold change)",
                  fontsize=10.5, color=MUTED)
    ax.set_title("Split the same %s samples ever more unevenly: nothing changes"
                 % format(rows[0]["n_total"], ","),
                 fontsize=12.5, color=INK, fontweight="bold", pad=12, loc="left")
    tidy(ax)

    fig.subplots_adjust(left=0.105, right=0.985, top=0.855, bottom=0.185)
    save(fig, outdir, "fig_one")


# ------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--counts", required=True, help="faqat ustun nomlari o'qiladi")
    ap.add_argument("--meta", required=True)
    ap.add_argument("--group-col", required=True)
    ap.add_argument("--reference", required=True)
    ap.add_argument("--treatment", required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--outdir", default="imbalance_out",
                    help="CSV lar turgan papka, rasmlar ham shu yerga tushadi")
    a = ap.parse_args()

    ref_path = os.path.join(a.outdir, "pooled_reference.csv")
    if not os.path.exists(ref_path):
        sys.exit("topilmadi: %s\nAvval imbalance_experiment.py ni yurgizing." % ref_path)

    # namunalar tartibini aynan tiklash, assign_sites shunga bog'liq
    header = pd.read_csv(a.counts, sep="\t", index_col=0, nrows=0)
    meta = pd.read_csv(a.meta, sep="\t", index_col=0)
    common = [c for c in header.columns if c in meta.index]
    meta = meta.loc[common]
    g = meta[a.group_col].astype(str).values
    keep = np.isin(g, [a.reference, a.treatment])
    g = g[keep]
    gi = (g == a.treatment).astype(int)
    n_total = len(gi)
    print("[data] %d namuna  (%s=%d, %s=%d)"
          % (n_total, a.reference, int((gi == 0).sum()),
             a.treatment, int((gi == 1).sum())))

    X = np.column_stack([np.ones(n_total), gi]).astype(float)
    p = X.shape[1]
    ref = load(ref_path)

    rows = []
    for name, props, starve in CONFIGS:
        stem = name.replace("\n", "_").replace(" ", "_")
        path = os.path.join(a.outdir, "federated_%s.csv" % stem)
        if not os.path.exists(path):
            print("   o'tkazib yuborildi, topilmadi: %s" % path)
            continue
        site_of = assign_sites(gi, props, a.seed, starve_site0=starve)
        sites = [(int(((site_of == s) & (gi == 0)).sum()),
                  int(((site_of == s) & (gi == 1)).sum())) for s in range(3)]
        tot = [c + t for c, t in sites]
        rows.append(dict(name=name, sites=sites, ranks=local_ranks(X, site_of),
                         p=p, ratio=max(tot) / min(tot), n_total=n_total,
                         ref_name=a.reference, trt_name=a.treatment,
                         cmp=compare(ref, load(path))))

    if not rows:
        sys.exit("hech qanday federated_*.csv topilmadi")

    print("\n" + "=" * 96)
    print("%-20s %8s %12s %12s %10s %9s %8s" %
          ("split", "ratio", "max |d|", "Pearson r", "Jaccard", "DEGs", "shared"))
    print("-" * 96)
    for r in rows:
        c = r["cmp"]
        print("%-20s %7.1fx %12.2e %12.8f %10.4f %9s %8s"
              % (r["name"].replace("\n", " "), r["ratio"], c["maxd"], c["r"],
                 c["jac"], format(c["degs"], ","), format(c["shared"], ",")))
    print("-" * 96)
    print("pooled mos yozuv: %s DEG" % format(rows[0]["cmp"]["degs_ref"], ","))
    for r in rows:
        if any(rk < r["p"] for rk in r["ranks"]):
            print("   %-20s lokal ranklar %s, ya'ni kamida bitta sayt "
                  "modelni yolg'iz sozlay olmaydi"
                  % (r["name"].replace("\n", " "),
                     ", ".join("%d/%d" % (rk, r["p"]) for rk in r["ranks"])))

    pd.DataFrame([{"split": r["name"].replace("\n", " "),
                   "ratio": round(r["ratio"], 2),
                   "site_sizes": "/".join(str(c + t) for c, t in r["sites"]),
                   "local_ranks": "/".join(str(rk) for rk in r["ranks"]),
                   "p": r["p"],
                   "max_abs_diff": r["cmp"]["maxd"],
                   "median_abs_diff": r["cmp"]["medd"],
                   "pearson_r": r["cmp"]["r"],
                   "jaccard": r["cmp"]["jac"],
                   "degs": r["cmp"]["degs"],
                   "degs_pooled": r["cmp"]["degs_ref"],
                   "shared": r["cmp"]["shared"]} for r in rows]).to_csv(
        os.path.join(a.outdir, "imbalance_summary.csv"), index=False)
    print("\nrasmlar:")
    fig_sites(rows, a.outdir)
    fig_exact(rows, a.outdir)
    fig_one(rows, a.outdir)
    print("   imbalance_summary.csv")
    print("\nhammasi %s/ ichida" % a.outdir)


if __name__ == "__main__":
    main()
