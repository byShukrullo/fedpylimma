"""
compare_federated_fedpydeseq2.py
=================================
COMPARISON 2: fedpylimma (federated) vs FedPyDESeq2 (federated)

Both are Python and both are FEDERATED.
The difference: fedpylimma  = limma-voom (linear model) + Flower
                              (the standalone core is used here)
                FedPyDESeq2 = DESeq2 (NB-GLM) + Substra

The same two-client split is used for both, so the comparison is fair:
  client_0: 5 B6 + 6 D2
  client_1: 5 B6 + 5 D2

Measures:
  - runtime (wall-clock, har tool)
  - DEG concordance (Jaccard, F1, Pearson r log2FC)

Run from the fedlimma directory, inside fedlimma/.venv:
  python compare_federated_fedpydeseq2.py
"""

import time
import json
from pathlib import Path

import numpy as np
import pandas as pd

from fedlimma_core import FedLimmaClient, run_fedlimma

# ----------------------------------------------------------
# PATHS, adjust if needed
# ----------------------------------------------------------
COMP_DIR = Path.home() / "federated-dea-comparison"
DATA_DIR = COMP_DIR / "data"
FED_DIR = DATA_DIR / "federated_clients"
RESULTS_DIR = COMP_DIR / "results"


# ----------------------------------------------------------
# Data loading and split, EXACTLY as in the FedPyDESeq2 script
# ----------------------------------------------------------
def load_and_split():
    counts = pd.read_csv(DATA_DIR / "bottomly_counts_filtered.txt",
                         sep="\t", index_col=0).T  # samples x genes
    meta = pd.read_csv(DATA_DIR / "bottomly_metadata.txt",
                       sep="\t", index_col=0)
    meta = meta[["strain"]].rename(columns={"strain": "condition"})

    np.random.seed(42)
    b6 = meta[meta["condition"] == "B6"].index.tolist()
    d2 = meta[meta["condition"] == "D2"].index.tolist()
    c1 = b6[0:5] + d2[0:6]    # 11 samples
    c2 = b6[5:10] + d2[6:11]  # 10 samples
    return counts, meta, {"center_0": c1, "center_1": c2}


# ----------------------------------------------------------
# fedpylimma FEDERATED (2 clients, bir xil split)
# ----------------------------------------------------------
def run_fedpylimma_federated(counts, meta, clients):
    fed_clients = []
    for name, samples in clients.items():
        cnt = counts.loc[samples].T  # genes x samples
        cnt = cnt.round().astype(int)
        g = meta.loc[samples, "condition"]
        group_int = (g == "D2").astype(int).values
        design = pd.DataFrame(
            {"intercept": np.ones(len(g), dtype=int), "group": group_int},
            index=samples,
        )
        fed_clients.append(FedLimmaClient(cnt, design, name=name))

    t0 = time.perf_counter()
    table, _ = run_fedlimma(fed_clients, design_cols=["intercept", "group"],
                            contrast_idx=1)
    elapsed = time.perf_counter() - t0
    out = table[["gene", "logFC", "P.Value", "adj.P.Val"]].copy()
    return out, elapsed


# ----------------------------------------------------------
# FedPyDESeq2 FEDERATED (sizning ishlaydigan setup)
# ----------------------------------------------------------
OPENER_CODE = '''
import pathlib
import anndata as ad
import pandas as pd
import substratools as tools

class BottomlyOpener(tools.Opener):
    def fake_data(self, n_samples=None):
        import numpy as np
        n = n_samples or 10
        counts = pd.DataFrame(np.random.randint(0,100,(n,100)),
            columns=[f"gene_{i}" for i in range(100)])
        metadata = pd.DataFrame({"condition":["B6"]*(n//2)+["D2"]*(n-n//2)},
            index=counts.index)
        return ad.AnnData(X=counts.values, obs=metadata,
            var=pd.DataFrame(index=counts.columns))
    def get_data(self, folders):
        folder = pathlib.Path(folders[0])
        counts = pd.read_csv(folder/"counts.csv", index_col=0)
        metadata = pd.read_csv(folder/"metadata.csv", index_col=0)
        common = counts.index.intersection(metadata.index)
        counts = counts.loc[common]; metadata = metadata.loc[common]
        adata = ad.AnnData(X=counts.values.astype(float), obs=metadata,
            var=pd.DataFrame(index=counts.columns))
        adata.uns["center_id"] = folder.name
        return adata
    def save_predictions(self, predictions, path):
        predictions.to_csv(path)

opener = BottomlyOpener()
'''


def run_fedpydeseq2_federated(counts, meta, clients):
    from fedpydeseq2.fedpydeseq2_pipeline import run_fedpydeseq2_experiment

    FED_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    for name, samples in clients.items():
        d = FED_DIR / name
        d.mkdir(exist_ok=True)
        counts.loc[samples].astype(int).to_csv(d / "counts.csv")
        meta.loc[samples].to_csv(d / "metadata.csv")
        with open(d / "opener.py", "w") as f:
            f.write(OPENER_CODE)
        with open(d / "description.md", "w") as f:
            f.write(f"# Bottomly {name}")

    save_dir = RESULTS_DIR / "fedpydeseq2_compare2_run"
    save_dir.mkdir(exist_ok=True)

    t0 = time.perf_counter()
    results = run_fedpydeseq2_experiment(
        n_centers=2, backend="subprocess", simulate=True,
        register_data=True, centers_root_directory=FED_DIR,
        asset_directory=FED_DIR / "center_0",
        compute_plan_name="Bottomly_Compare2",
        dataset_name="Bottomly", save_filepath=save_dir,
        design_factors="condition", ref_levels={"condition": "B6"},
        contrast=["condition", "D2", "B6"], clean_models=False,
    )
    elapsed = time.perf_counter() - t0

    lfc_df = results["LFC"]
    if isinstance(lfc_df, pd.DataFrame):
        col = [c for c in lfc_df.columns if "D2" in c and "B6" in c]
        lfc = lfc_df[col[0]] if col else lfc_df.iloc[:, 1]
    else:
        lfc = pd.Series(lfc_df[:, 1], index=results["gene_names"])

    out = pd.DataFrame({
        "gene": list(results["gene_names"]),
        "logFC": np.asarray(lfc),
        "P.Value": np.asarray(results["p_values"]),
        "adj.P.Val": np.asarray(results["padj"]),
    })
    out["gene"] = out["gene"].astype(str)
    return out, elapsed


# ----------------------------------------------------------
# Concordance
# ----------------------------------------------------------
def concordance(a, b, cutoff=0.05):
    m = a.merge(b, on="gene", suffixes=("_lim", "_des"))
    m = m[m[["logFC_lim", "logFC_des"]].notna().all(axis=1)]
    r = np.corrcoef(m["logFC_lim"], m["logFC_des"])[0, 1]
    deg_a = set(m.loc[m["adj.P.Val_lim"] < cutoff, "gene"])
    deg_b = set(m.loc[m["adj.P.Val_des"] < cutoff, "gene"])
    inter, union = deg_a & deg_b, deg_a | deg_b
    jacc = len(inter) / len(union) if union else 1.0
    prec = len(inter) / len(deg_a) if deg_a else 1.0
    rec = len(inter) / len(deg_b) if deg_b else 1.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    return {"n_common": len(m), "pearson_r_lfc": r,
            "jaccard": jacc, "f1": f1,
            "n_deg_fedpylimma": len(deg_a),
            "n_deg_fedpydeseq2": len(deg_b),
            "n_deg_shared": len(inter)}


def main():
    print("=" * 60)
    print(" COMPARISON 2: fedpylimma vs FedPyDESeq2 (both federated)")
    print("=" * 60)

    counts, meta, clients = load_and_split()
    print("\nSplit:")
    for name, s in clients.items():
        c = meta.loc[s, "condition"].value_counts()
        print(f"  {name}: {len(s)} samples (B6={c.get('B6',0)}, D2={c.get('D2',0)})")

    print("\n[1/2] fedpylimma federated...")
    lim_tbl, lim_time = run_fedpylimma_federated(counts, meta, clients)
    print(f"      runtime: {lim_time:.2f}s  genes: {len(lim_tbl)}")

    print("\n[2/2] FedPyDESeq2 federated...")
    des_tbl, des_time = run_fedpydeseq2_federated(counts, meta, clients)
    print(f"      runtime: {des_time:.2f}s  genes: {len(des_tbl)}")

    print("\n[concordance]")
    conc = concordance(lim_tbl, des_tbl)
    for k, v in conc.items():
        print(f"      {k:20s} {v}")

    result = {
        "dataset": "Bottomly",
        "comparison": "fedpylimma_federated vs fedpydeseq2_federated",
        "runtime": {
            "fedpylimma_federated_s": lim_time,
            "fedpydeseq2_federated_s": des_time,
            "speedup": des_time / lim_time,
        },
        "concordance": conc,
    }
    with open("bottomly_compare2.json", "w") as f:
        json.dump(result, f, indent=2, default=float)
    print(f"\n[saved] bottomly_compare2.json")
    print(f"\n  SUMMARY:")
    print(f"    fedpylimma: {lim_time:.2f}s   FedPyDESeq2: {des_time:.2f}s   "
          f"({des_time/lim_time:.0f}x)")
    print(f"    Pearson r (log2FC): {conc['pearson_r_lfc']:.4f}   "
          f"F1: {conc['f1']:.4f}")


if __name__ == "__main__":
    main()
