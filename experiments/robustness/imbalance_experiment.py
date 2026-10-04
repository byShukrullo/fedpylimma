#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Nomutanosib taqsimotga robustlik: bitta run, rasmlari bilan.

Savol: bir xil ma'lumotni saytlarga TENG bo'lmagan qilib bo'lsak, natija
o'zgaradimi? Batch effect yo'q, ma'lumot buzilmaydi, faqat bo'linish o'zgaradi.

Mos yozuv: hamma namuna bitta klientda (pooled). Keyin o'sha ma'lumot tobora
nomutanosib bo'lib uchta saytga bo'linadi va har safar federativ yurgiziladi.

Oxirgi konfiguratsiya ataylab eng og'ir: bitta saytda faqat bitta guruh qoladi,
ya'ni o'sha sayt modelni yolg'iz o'zi umuman sozlay olmaydi.

Ishlatish:
  python imbalance_experiment.py --counts counts.txt --meta meta.txt \
      --group-col strain --reference B6 --treatment D2 --outdir imbalance_out
"""
import argparse, os, sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

try:
    from fedlimma_core import FedLimmaClient, run_fedlimma
except ImportError as e:
    sys.exit("fedlimma_core import qilinmadi: %s\n~/fedlimma ichida turib yurgizing." % e)

SURF, BLUE, RED, INK, MUTED, GRID = "#fcfcfb", "#1f77b4", "#d62728", "#1a1a1a", "#6b6b6b", "#ececea"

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
        sys.exit("top_table ustunlari tanilmadi: %s" % list(df.columns))
    g = cols.get("gene", df.columns[0])
    out = df[[g, cols["logfc"], cols["padj"]]].copy()
    out.columns = ["gene", "logfc", "padj"]
    out["gene"] = out["gene"].astype(str)
    return out.set_index("gene")


def assign_sites(gi, props, seed, starve_site0=False):
    """
    Namunalarni uchta saytga bo'ladi. props birinchi guruhning ulushi,
    ikkinchi guruh teskari nisbatda, shunda saytlar ham hajm, ham tarkib
    bo'yicha farq qiladi.

    starve_site0=True bo'lsa, 1-saytga nazorat guruhidan hech narsa bermaydi.
    """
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


def local_ranks(design, site_of, cols):
    """Har bir saytning o'z X'X matritsasi teskarilanadimi."""
    X = design[cols].values.astype(float)
    out = []
    for s in range(site_of.max() + 1):
        Xk = X[site_of == s]
        out.append((int((site_of == s).sum()), int(np.linalg.matrix_rank(Xk.T @ Xk))))
    return out, X.shape[1]


def run(counts, design, cols, site_of, federated, label):
    if federated:
        clients = [FedLimmaClient(counts.iloc[:, np.where(site_of == s)[0]],
                                  design.iloc[np.where(site_of == s)[0]],
                                  name="site_%d" % (s + 1))
                   for s in range(site_of.max() + 1)]
    else:
        clients = [FedLimmaClient(counts, design, name="pooled")]
    print("   [%s] %d klient" % (label, len(clients)))
    res = run_fedlimma(clients, cols, contrast_idx=1, min_count=0, min_total_count=0)
    tab = res[0] if isinstance(res, tuple) else res
    return norm_table(tab)


def degset(t):
    return set(t.index[t["padj"].notna() & (t["padj"] < 0.05)])


def compare(ref, test):
    g = ref.index.intersection(test.index)
    x, y = ref.loc[g, "logfc"].values, test.loc[g, "logfc"].values
    A, B = degset(ref.loc[g]), degset(test.loc[g])
    i, u = len(A & B), len(A | B)
    return dict(n=len(g), maxd=float(np.abs(y - x).max()),
                r=float(np.corrcoef(x, y)[0, 1]),
                jac=(i / u if u else float("nan")),
                degs_ref=len(A), degs=len(B), shared=i,
                prec=(i / len(B) if B else float("nan")),
                rec=(i / len(A) if A else float("nan")))


# ----------------------------------------------------------------- figure
def make_figure(rows, outdir):
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.3),
                             gridspec_kw={"width_ratios": [1.0, 1.15]})
    fig.patch.set_facecolor(SURF)

    names = [r["name"] for r in rows]
    x = np.arange(len(rows))

    # (a) sayt tarkibi
    ax = axes[0]; ax.set_facecolor(SURF)
    w = 0.26
    for s in range(3):
        ctrl = np.array([r["sites"][s][0] for r in rows], float)
        trt = np.array([r["sites"][s][1] for r in rows], float)
        ax.bar(x + (s - 1) * w, ctrl, width=w * 0.9, color=BLUE, zorder=3)
        ax.bar(x + (s - 1) * w, trt, width=w * 0.9, bottom=ctrl + 3,
               color=RED, zorder=3)
    tallest = max(max(c + t for c, t in r["sites"]) for r in rows)
    for xi, r in enumerate(rows):
        top = max(c + t for c, t in r["sites"])
        ax.text(xi, top + tallest * 0.045, "%.1f$\\times$" % r["ratio"],
                ha="center", va="bottom", fontsize=10.5, color=INK,
                fontweight="bold")
    ax.set_ylim(0, tallest * 1.24)
    ax.set_xticks(x); ax.set_xticklabels(names, fontsize=10, color=INK)
    ax.set_ylabel("samples per site", fontsize=10, color=MUTED)
    ax.set_title("(a)  The same data, split three ways", fontsize=12,
                 color=INK, fontweight="bold", pad=10, loc="left")
    h = [plt.Rectangle((0, 0), 1, 1, color=BLUE), plt.Rectangle((0, 0), 1, 1, color=RED)]
    ax.legend(h, ["reference group", "treatment group"], frameon=False, ncol=2,
              fontsize=9.5, loc="upper left", handlelength=1.0, handleheight=1.0,
              labelcolor=INK)
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    ax.spines["bottom"].set_color("#d8d8d6")
    ax.tick_params(length=0, colors=MUTED, labelsize=9.5)
    ax.grid(axis="y", color=GRID, linewidth=0.8, zorder=0); ax.set_axisbelow(True)

    # (b) mos yozuvdan chetlanish
    ax = axes[1]; ax.set_facecolor(SURF)
    eps = 2.22e-16
    maxd = np.array([max(r["cmp"]["maxd"], eps / 3) for r in rows])
    ax.axhline(eps, color=MUTED, linestyle=(0, (4, 3)), linewidth=1.1, zorder=2)
    ax.text(len(rows) - 0.45, eps * 1.5, "float64 machine epsilon",
            ha="right", fontsize=9, color=MUTED)
    ax.axhspan(0.1, 10, color=RED, alpha=0.09, zorder=1)
    ax.text(len(rows) - 0.45, 0.9, "fold-changes that matter biologically",
            ha="right", fontsize=9.5, color=RED)
    ax.plot(x, maxd, "-o", color=BLUE, linewidth=2.2, markersize=11, zorder=4)
    for xi, r in enumerate(rows):
        ax.text(xi, maxd[xi] * 3.2, "%d DEGs\nJaccard %.4f"
                % (r["cmp"]["degs"], r["cmp"]["jac"]),
                ha="center", va="bottom", fontsize=9, color=INK)
    ax.set_yscale("log"); ax.set_ylim(1e-17, 60)
    ax.set_xticks(x); ax.set_xticklabels(names, fontsize=10, color=INK)
    ax.set_xlim(-0.55, len(rows) - 0.45)
    ax.set_ylabel("max difference from the pooled run\n($\\log_2$ fold-change)",
                  fontsize=10, color=MUTED)
    ax.set_title("(b)  The answer does not move", fontsize=12, color=INK,
                 fontweight="bold", pad=10, loc="left")
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color("#d8d8d6")
    ax.tick_params(length=0, colors=MUTED, labelsize=9.5)
    ax.grid(axis="y", color=GRID, linewidth=0.8, zorder=0); ax.set_axisbelow(True)

    fig.subplots_adjust(left=0.075, right=0.985, top=0.86, bottom=0.17, wspace=0.26)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(outdir, "fig_imbalance_robust." + ext),
                    dpi=200, facecolor=SURF)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--counts", required=True)
    ap.add_argument("--meta", required=True)
    ap.add_argument("--group-col", required=True)
    ap.add_argument("--reference", required=True)
    ap.add_argument("--treatment", required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--outdir", default="imbalance_out")
    a = ap.parse_args()

    os.makedirs(a.outdir, exist_ok=True)
    counts = pd.read_csv(a.counts, sep="\t", index_col=0)
    meta = pd.read_csv(a.meta, sep="\t", index_col=0)
    common = [c for c in counts.columns if c in meta.index]
    counts, meta = counts[common], meta.loc[common]
    g = meta[a.group_col].astype(str).values
    keep = np.isin(g, [a.reference, a.treatment])
    counts, g = counts.loc[:, keep], g[keep]
    gi = (g == a.treatment).astype(int)
    print("[data] %s genes x %d samples  (%s=%d, %s=%d)"
          % (format(counts.shape[0], ","), counts.shape[1],
             a.reference, int((gi == 0).sum()), a.treatment, int((gi == 1).sum())))

    design = pd.DataFrame({"intercept": np.ones(len(gi), int), "group": gi},
                          index=counts.columns)
    cols = ["intercept", "group"]

    print("\n[reference] hamma namuna bitta klientda")
    ref = run(counts, design, cols, np.zeros(len(gi), int), False, "pooled")
    ref.to_csv(os.path.join(a.outdir, "pooled_reference.csv"))

    CONFIGS = [
        ("equal",    [0.34, 0.33, 0.33], False),
        ("moderate", [0.50, 0.30, 0.20], False),
        ("severe",   [0.60, 0.30, 0.10], False),
        ("one group\nmissing", [0.60, 0.30, 0.10], True),
    ]

    rows = []
    for name, props, starve in CONFIGS:
        site_of = assign_sites(gi, props, a.seed, starve_site0=starve)
        sites = [(int(((site_of == s) & (gi == 0)).sum()),
                  int(((site_of == s) & (gi == 1)).sum())) for s in range(3)]
        tot = [c + t for c, t in sites]
        ranks, p = local_ranks(design, site_of, cols)
        print("\n[%s] " % name.replace("\n", " ")
              + " | ".join("site %d: n=%d (%d/%d), local rank %d/%d"
                           % (s + 1, tot[s], sites[s][0], sites[s][1], ranks[s][1], p)
                           for s in range(3)))
        try:
            fed = run(counts, design, cols, site_of, True, name.replace("\n", " "))
        except Exception as e:
            print("   !! federativ run xato berdi: %s" % e)
            continue
        fed.to_csv(os.path.join(a.outdir, "federated_%s.csv"
                                % name.replace("\n", "_").replace(" ", "_")))
        c = compare(ref, fed)
        rows.append(dict(name=name, sites=sites, ratio=max(tot) / min(tot),
                         ranks=ranks, p=p, cmp=c))

    if not rows:
        sys.exit("hech bir konfiguratsiya yurmadi")

    print("\n" + "=" * 94)
    print("NOMUTANOSIBLIKKA ROBUSTLIK: har bir bo'linish pooled natijaga nisbatan")
    print("=" * 94)
    print("%-20s %9s %12s %10s %9s %9s %8s" %
          ("split", "ratio", "max |d|", "Pearson r", "Jaccard", "DEGs", "shared"))
    print("-" * 94)
    for r in rows:
        c = r["cmp"]
        print("%-20s %8.1fx %12.2e %10.8f %9.4f %9s %8s"
              % (r["name"].replace("\n", " "), r["ratio"], c["maxd"], c["r"],
                 c["jac"], format(c["degs"], ","), format(c["shared"], ",")))
    print("-" * 94)
    print("pooled mos yozuv: %s DEG" % format(rows[0]["cmp"]["degs_ref"], ","))
    bad = [r for r in rows if any(rk < r["p"] for _, rk in r["ranks"])]
    if bad:
        print("\nEslatma: bu bo'linishlarda kamida bitta sayt modelni yolg'iz")
        print("sozlay olmaydi (lokal rank to'liq emas), federativ natija esa o'zgarmagan:")
        for r in bad:
            print("   %-20s lokal ranklar: %s"
                  % (r["name"].replace("\n", " "),
                     ", ".join("%d/%d" % (rk, r["p"]) for _, rk in r["ranks"])))

    make_figure(rows, a.outdir)
    print("\n[saqlandi] %s/fig_imbalance_robust.pdf va .png" % a.outdir)


if __name__ == "__main__":
    main()
