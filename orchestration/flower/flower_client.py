"""
flower_client.py
=================
Flower Client wrapping FedLimmaClient — STATELESS edition.

In flwr's Ray-based simulation, clients are recreated fresh on every
round, so we cannot rely on instance attributes persisting between
rounds. Instead, every round the server sends back enough payload for
the client to reconstruct any prior state (kept genes, norm factors,
voom weights), then computes that round's local statistics.
"""

import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import flwr as fl
from flwr.common import (
    Code, FitIns, FitRes, Status, GetParametersRes,
    EvaluateIns, EvaluateRes, Parameters,
    parameters_to_ndarrays, ndarrays_to_parameters,
)

from fedlimma_core import FedLimmaClient


def _dict_to_parameters(d: dict) -> Parameters:
    blob = pickle.dumps(d)
    arr = np.frombuffer(blob, dtype=np.uint8)
    return ndarrays_to_parameters([arr])


def _parameters_to_dict(p: Parameters) -> dict:
    arrs = parameters_to_ndarrays(p)
    return pickle.loads(arrs[0].tobytes())


class FedLimmaFlowerClient(fl.client.Client):
    def __init__(self, counts_path, meta_path, group_col,
                 reference, treatment, covariates="", client_name="client"):
        self.client_name = client_name
        self.counts_path = counts_path
        self.meta_path = meta_path
        self.group_col = group_col
        self.reference = reference
        self.treatment = treatment
        self.covariates = covariates
        self.fed = self._build_client()
        print(f"[{client_name}] initialized: "
              f"{self.fed.counts.shape[0]} genes x {self.fed.n_samples} samples")

    def _build_client(self):
        def _sep(p):
            return "\t" if Path(p).suffix in (".tsv", ".txt") else ","
        counts = pd.read_csv(self.counts_path, sep=_sep(self.counts_path),
                              index_col=0).round().astype(int)
        meta = pd.read_csv(self.meta_path, sep=_sep(self.meta_path), index_col=0)
        if len(meta.columns):
            c0 = meta.columns[0]
            if meta[c0].astype(str).tolist() == meta.index.astype(str).tolist():
                meta = meta.drop(columns=[c0])
        common = [s for s in counts.columns if s in meta.index]
        counts = counts[common]
        meta = meta.loc[common]
        g = meta[self.group_col].astype(str)
        keep = g.isin([self.reference, self.treatment])
        counts = counts.loc[:, keep.values]
        meta = meta.loc[keep.values]
        g = g[keep]
        group_int = (g == self.treatment).astype(int).values
        design = pd.DataFrame({
            "intercept": np.ones(len(g), dtype=int),
            "group": group_int,
        }, index=meta.index)
        if self.covariates:
            for col in self.covariates.split(","):
                col = col.strip()
                if not col:
                    continue
                v = meta[col]
                if v.dtype == object or str(v.dtype).startswith("category"):
                    dummies = pd.get_dummies(v, prefix=col, drop_first=True).astype(int)
                    for dc in dummies.columns:
                        design[dc] = dummies[dc].values
                else:
                    design[col] = (v - v.mean()).values
        return FedLimmaClient(counts, design, name="fed")

    def _restore_state(self, payload: dict):
        """Re-apply any state needed before this round's computation."""
        if "keep_genes" in payload:
            self.fed.apply_gene_filter(payload["keep_genes"])
        if "norm_factors_by_client" in payload:
            nf = payload["norm_factors_by_client"][self.client_name]
            self.fed.set_norm_factors(nf)
        if ("voom_trend" in payload and "beta0_for_weights" in payload):
            self.fed._beta_cache = payload["beta0_for_weights"]
            self.fed.compute_weights(payload["voom_trend"])

    def get_parameters(self, ins):
        return GetParametersRes(
            status=Status(code=Code.OK, message="OK"),
            parameters=_dict_to_parameters({}),
        )

    def fit(self, ins: FitIns) -> FitRes:
        config = ins.config
        round_id = int(config.get("round", 0))
        payload = _parameters_to_dict(ins.parameters) \
            if ins.parameters.tensors else {}

        self._restore_state(payload)

        if round_id == 1:
            local = self.fed.local_filter_stats(
                group_col=config["group_col"], min_cpm=config["min_cpm"])
        elif round_id == 2:
            local = self.fed.local_uq_factor(payload["n_allzero"])
        elif round_id == 3:
            local = self.fed.local_voom_stats()
        elif round_id == 4:
            beta0 = payload["beta0"]
            self.fed._beta_cache = beta0
            local = self.fed.local_residuals(beta0)
        elif round_id == 5:
            local = self.fed.local_weighted_xtx_xty()
        elif round_id == 6:
            beta_w = payload["beta_w"]
            local = self.fed.local_weighted_ss(beta_w)
        else:
            raise ValueError(f"Unknown round_id: {round_id}")

        return FitRes(
            status=Status(code=Code.OK, message="OK"),
            parameters=_dict_to_parameters(local),
            num_examples=self.fed.n_samples,
            metrics={"client": self.client_name},
        )

    def evaluate(self, ins):
        return EvaluateRes(
            status=Status(code=Code.OK, message="OK"),
            loss=0.0,
            num_examples=self.fed.n_samples,
            metrics={},
        )


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--server", default="127.0.0.1:8080")
    ap.add_argument("--counts", required=True)
    ap.add_argument("--meta", required=True)
    ap.add_argument("--group-col", required=True)
    ap.add_argument("--reference", required=True)
    ap.add_argument("--treatment", required=True)
    ap.add_argument("--covariates", default="")
    ap.add_argument("--name", default="client")
    args = ap.parse_args()

    client = FedLimmaFlowerClient(
        counts_path=args.counts, meta_path=args.meta,
        group_col=args.group_col,
        reference=args.reference, treatment=args.treatment,
        covariates=args.covariates,
        client_name=args.name,
    )
    fl.client.start_client(server_address=args.server, client=client)


if __name__ == "__main__":
    main()
