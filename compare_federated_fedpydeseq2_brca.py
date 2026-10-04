"""
compare_federated_fedpydeseq2_brca.py
======================================
TAQQOSLASH 2 (BRCA n=200): fedpylimma federated vs FedPyDESeq2 federated

Mavjud brca200_clients/ papkalaridagi AYNAN bir xil split ikkala tool uchun
ishlatiladi (adolatli taqqoslash).

Ishga tushirish (fedlimma/.venv ichida, fedlimma papkasida):
  python compare_federated_fedpydeseq2_brca.py
"""

import time
import json
from pathlib import Path

import numpy as np
import pandas as pd

from fedlimma_core import FedLimmaClient, run_fedlimma

COMP_DIR = Path.home() / "federated-dea-comparison"
FED_DIR = COMP_DIR / "data" / "brca200_clients"
RESULTS_DIR = COMP_DIR / "results"
CENTERS = ["center_0", "center_1"]


# ----------------------------------------------------------
# Mavjud client fayllaridan o'qish (ikkala tool bir xil ishlatadi)
# ----------------------------------------------------------
def load_client_data():
    """Har client uchun counts (samples x genes) va metadata o'qiydi."""
    data = {}
    for c in CENTERS:
        d = FED_DIR / c
        counts = pd.read_csv(d / "counts.csv", index_col=0)      # samples x genes
        meta = pd.read_csv(d / "metadata.csv", index_col=0)
        data[c] = {"counts": counts, "meta": meta}
    return data


# ----------------------------------------------------------
# fedpylimma FEDERATED — mavjud client split bilan
# ----------------------------------------------------------
def run_fedpylimma_federated(data):
    fed_clients = []
    for c in CENTERS:
        counts = data[c]["counts"].T          # genes x samples
        counts = counts.round().astype(int)
        meta = data[c]["meta"]
        g = meta["condition"]
        group_int = (g == "Tumor").astype(int).values
        design = pd.DataFrame(
            {"intercept": np.ones(len(g), dtype=int), "group": group_int},
            index=counts.columns,
        )
        fed_clients.append(FedLimmaClient(counts, design, name=c))

    t0 = time.perf_counter()
    table, _ = run_fedlimma(fed_clients, design_cols=["intercept", "group"],
                            contrast_idx=1)
    elapsed = time.perf_counter() - t0
    out = table[["gene", "logFC", "P.Value", "adj.P.Val"]].copy()
    return out, elapsed


# ----------------------------------------------------------
# FedPyDESeq2 FEDERATED — sizning ishlaydigan setup
# ----------------------------------------------------------
def run_fedpydeseq2_federated():
    from fedpydeseq2.fedpydeseq2_pipeline import run_fedpydeseq2_experiment

    save_dir = RESULTS_DIR / "brca200_compare2_run"
    save_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    results = run_fedpydeseq2_experiment(
        n_centers=2, backend="subprocess", simulate=True,
        register_data=True, centers_root_directory=FED_DIR,
        asset_directory=FED_DIR / "center_0",
        compute_plan_name="BRCA200_Compare2",
        dataset_name="BRCA200", save_filepath=save_dir,
        design_factors="condition", ref_levels={"condition": "Normal"},
        contrast=["condition", "Tumor", "Normal"], clean_models=False,
    )
    elapsed = time.perf_counter() - t0

    lfc_df = results["LFC"]
    if isinstance(lfc_df, pd.DataFrame):
        col = [c for c in lfc_df.columns if "Tumor" in c]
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
    print(" TAQQOSLASH 2 (BRCA n=200): fedpylimma vs FedPyDESeq2")
    print(" (ikkalasi federated, bir xil split)")
    print("=" * 60)

    data = load_client_data()
    for c in CENTERS:
        vc = data[c]["meta"]["condition"].value_counts().to_dict()
        print(f"  {c}: {data[c]['counts'].shape[0]} samples, "
              f"{data[c]['counts'].shape[1]} genes  {vc}")

    print("\n[1/2] fedpylimma federated...")
    lim_tbl, lim_time = run_fedpylimma_federated(data)
    print(f"      runtime: {lim_time:.2f}s  genes: {len(lim_tbl)}")

    print("\n[2/2] FedPyDESeq2 federated (~15-25 daqiqa)...")
    des_tbl, des_time = run_fedpydeseq2_federated()
    print(f"      runtime: {des_time:.2f}s  genes: {len(des_tbl)}")

    print("\n[concordance]")
    conc = concordance(lim_tbl, des_tbl)
    for k, v in conc.items():
        print(f"      {k:20s} {v}")

    result = {
        "dataset": "BRCA200",
        "comparison": "fedpylimma_federated vs fedpydeseq2_federated",
        "runtime": {
            "fedpylimma_federated_s": lim_time,
            "fedpydeseq2_federated_s": des_time,
            "speedup": des_time / lim_time,
        },
        "concordance": conc,
    }
    with open("brca_compare2.json", "w") as f:
        json.dump(result, f, indent=2, default=float)
    print(f"\n[saved] brca_compare2.json")
    print(f"\n  SUMMARY:")
    print(f"    fedpylimma: {lim_time:.2f}s   FedPyDESeq2: {des_time:.2f}s   "
          f"({des_time/lim_time:.0f}x)")
    print(f"    Pearson r (log2FC): {conc['pearson_r_lfc']:.4f}   "
          f"F1: {conc['f1']:.4f}")


if __name__ == "__main__":
    main()
