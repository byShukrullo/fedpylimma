"""
flower_strategy.py
===================
Custom Flower Strategy for the FedLimma 6-round protocol.

Unlike standard FedAvg-style strategies that aggregate gradients, this
strategy executes a *staged* protocol where each round:
    1. broadcasts a per-round configuration (and any data the clients
       need from the previous round's aggregation)
    2. collects pickled-dict responses from all clients
    3. runs a server-side aggregation step
    4. stores intermediate state for the next round

After round 6 the server runs eBayes + topTable and writes the final
results CSV.
"""

import pickle
from typing import List, Tuple, Dict, Optional

import numpy as np
import pandas as pd
import flwr as fl
from flwr.common import (
    Parameters, FitIns, FitRes, EvaluateIns, EvaluateRes,
    parameters_to_ndarrays, ndarrays_to_parameters,
    Scalar,
)
from flwr.server.client_manager import ClientManager
from flwr.server.client_proxy import ClientProxy
from flwr.server.strategy import Strategy

from fedlimma_core import FedLimmaServer


# Same helpers as in flower_client
def _dict_to_parameters(d: dict) -> Parameters:
    blob = pickle.dumps(d)
    arr = np.frombuffer(blob, dtype=np.uint8)
    return ndarrays_to_parameters([arr])


def _parameters_to_dict(p: Parameters) -> dict:
    arrs = parameters_to_ndarrays(p)
    return pickle.loads(arrs[0].tobytes())


# ----------------------------------------------------------
class FedLimmaStrategy(Strategy):

    def __init__(
        self,
        design_cols: List[str],
        contrast_idx: int = 1,
        group_col: str = "group",
        min_count: float = 0.0,
        min_total_count: float = 0.0,
        out_path: str = "fedlimma_results.csv",
        min_clients: int = 2,
    ):
        self.design_cols = design_cols
        self.contrast_idx = contrast_idx
        self.group_col = group_col
        self.min_count = min_count
        self.min_total_count = min_total_count
        self.out_path = out_path
        self.min_clients = min_clients

        self.server = FedLimmaServer(design_cols, contrast_idx=contrast_idx)
        # CUMULATIVE payload sent to clients (so stateless clients can
        # rebuild their state every round)
        self._cum_payload: dict = {}
        self._beta0 = None
        self._voom_trend = None
        self._beta_w = None
        self._top_table: Optional[pd.DataFrame] = None

    # ----- required Strategy methods -----
    def initialize_parameters(self, client_manager: ClientManager
                              ) -> Optional[Parameters]:
        return _dict_to_parameters({})

    def configure_fit(self, server_round: int, parameters: Parameters,
                      client_manager: ClientManager
                      ) -> List[Tuple[ClientProxy, FitIns]]:
        clients = client_manager.sample(
            num_clients=client_manager.num_available(),
            min_num_clients=self.min_clients,
        )
        config: Dict[str, Scalar] = {
            "round": server_round,
            "group_col": self.group_col,
        }
        # Build per-round payload: cumulative state + this-round-specific
        round_payload = dict(self._cum_payload)
        # Round 4 also needs beta0 (already in cum_payload via server_round=3
        # aggregate). Round 6 needs beta_w (set in round 5 aggregate).
        payload_params = _dict_to_parameters(round_payload)
        ins = FitIns(payload_params, config)
        return [(c, ins) for c in clients]

    def aggregate_fit(self, server_round: int,
                      results: List[Tuple[ClientProxy, FitRes]],
                      failures) -> Tuple[Optional[Parameters],
                                          Dict[str, Scalar]]:
        if failures:
            for f in failures:
                print(f"  [server] FAILURE: {f}")
        if not results:
            return None, {}

        # Unpack pickled dicts from each client
        client_dicts = [_parameters_to_dict(fr.parameters) for _, fr in results]
        n_clients = len(client_dicts)
        print(f"\n[server] Round {server_round} — {n_clients} clients responded")

        if server_round == 1:
            keep_genes = self.server.aggregate_filter(
                client_dicts,
                min_count=self.min_count,
                min_total_count=self.min_total_count,
            )
            print(f"  [round 1] kept {len(keep_genes)} genes")
            self._cum_payload["keep_genes"] = keep_genes
            self._cum_payload["n_allzero"] = self.server.n_allzero

        elif server_round == 2:
            nf_per_client = self.server.aggregate_uq(client_dicts)
            print(f"  [round 2] UQ normalization done")
            client_names = [fr.metrics.get("client", str(i))
                            for i, (_, fr) in enumerate(results)]
            self._cum_payload["norm_factors_by_client"] = \
                dict(zip(client_names, nf_per_client))

        elif server_round == 3:
            beta0 = self.server.aggregate_unweighted_fit(client_dicts)
            self._beta0 = beta0
            print(f"  [round 3] unweighted fit, beta shape {beta0.shape}")
            # round 4 client uses payload['beta0']
            self._cum_payload["beta0"] = beta0
            # also save for round-5 weight reconstruction
            self._cum_payload["beta0_for_weights"] = beta0

        elif server_round == 4:
            mean_lc, sigma = self.server.aggregate_residuals(client_dicts)
            voom_func = self.server.fit_voom_trend(mean_lc, sigma)
            self._voom_trend = voom_func
            print(f"  [round 4] voom trend fitted")
            self._cum_payload["voom_trend"] = voom_func
            # round 5 onwards: clients need to have voom weights; the
            # restore_state path uses voom_trend + beta0_for_weights

        elif server_round == 5:
            beta_w = self.server.aggregate_weighted_fit(client_dicts)
            self._beta_w = beta_w
            print(f"  [round 5] weighted fit done")
            self._cum_payload["beta_w"] = beta_w

        elif server_round == 6:
            self.server.aggregate_weighted_ss(client_dicts)
            self.server.ebayes()
            print(f"  [round 6] eBayes: s2_prior={self.server.s2_prior:.4f} "
                  f"df_prior={self.server.df_prior:.2f}")
            self._top_table = self.server.top_table()
            self._top_table.to_csv(self.out_path, index=False)
            print(f"  [server] saved {self.out_path} "
                  f"({len(self._top_table)} genes)")
            n_deg = (self._top_table["adj.P.Val"] < 0.05).sum()
            print(f"  [server] DEGs (adj.P.Val < 0.05): {n_deg}")

        return _dict_to_parameters({}), {}

    def configure_evaluate(self, server_round, parameters, client_manager):
        return []

    def aggregate_evaluate(self, server_round, results, failures):
        return None, {}

    def evaluate(self, server_round, parameters):
        return None


# ----------------------------------------------------------
# Note on the per-client norm_factors broadcast:
# In Flower 1.x the server sends the same payload to every client. To
# distribute per-client norm_factors correctly, the strategy sends a
# dict keyed by client name; each client extracts ITS OWN entry.
# We need to update the client to look up by name in round 3.
# ----------------------------------------------------------
