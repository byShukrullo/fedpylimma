"""
fedlimma_fedlang.py
====================
The fedlang-py port of fedpylimma, as a thin wrapper.

The existing, validated fedlimma_core.py math is left untouched and
wrapped inside a fedlang-py FedlangEntity. The same core therefore runs
under three frameworks: standalone, Flower and fedlang-py.

The classes live in this file. The entry point is run_fedlimma_fedlang.py.

fedlimma_core.py has to be importable, which it is when the scripts are
run from the repository root with PYTHONPATH=. fedlangpy has to be installed
in the active environment.
"""

import numpy as np
import pandas as pd
from fedlangpy.core.entities import FedlangEntity, pickle_io

from fedlimma_core import FedLimmaClient, FedLimmaServer


# ============================================================
# SERVER
# ============================================================
class FedLimmaFLServer(FedlangEntity):
    def __init__(self, design_cols=None, contrast_idx=1,
                 min_count=10, min_total_count=15, **kwargs):
        super().__init__(**kwargs)
        self.design_cols = design_cols or ["intercept", "group"]
        self.contrast_idx = contrast_idx
        self.min_count = min_count
        self.min_total_count = min_total_count
        self.core = FedLimmaServer(self.design_cols,
                                   contrast_idx=self.contrast_idx)
        self.beta0 = None
        self.vfunc = None
        self.beta_w = None
        self.final_table = None
        self._round = 0

    # ROUND 1 — filterByExpr
    @pickle_io
    def aggregate_filter(self, client_stats):
        keep = self.core.aggregate_filter(
            list(client_stats), self.min_count, self.min_total_count)
        # Round 2 needs the number of globally all-zero genes on the clients.
        return {"keep_genes": keep, "n_allzero": self.core.n_allzero}

    # ROUND 2 — UQ
    @pickle_io
    def aggregate_uq(self, client_stats):
        # The core returns one norm_factor list per client, in client order.
        norm_factors = self.core.aggregate_uq(list(client_stats))
        # Key them by client_id; the client order is client1, client2, ...
        # (run_experiment creates clients_dict in that order.)
        nf_dict = {f"client{i+1}": nf for i, nf in enumerate(norm_factors)}
        return nf_dict

    # ROUND 3 — unweighted fit
    @pickle_io
    def aggregate_unweighted_fit(self, client_stats):
        self.beta0 = self.core.aggregate_unweighted_fit(list(client_stats))
        return self.beta0

    # ROUND 4 — voom trend (residuals + fit_voom_trend)
    @pickle_io
    def aggregate_voom_trend(self, client_stats):
        mean_lc, sigma = self.core.aggregate_residuals(list(client_stats))
        self.vfunc = self.core.fit_voom_trend(mean_lc, sigma)
        # The voom trend function has to reach the clients, so it is pickled.
        return self.vfunc

    # ROUND 5 — weighted fit
    @pickle_io
    def aggregate_weighted_fit(self, client_stats):
        self.beta_w = self.core.aggregate_weighted_fit(list(client_stats))
        return self.beta_w

    # ROUND 6 — weighted SS + eBayes + topTable
    @pickle_io
    def aggregate_final(self, client_stats):
        self.core.aggregate_weighted_ss(list(client_stats))
        self.core.ebayes()
        self.final_table = self.core.top_table()
        # The result table does not have to be returned, since the server keeps
        # it, but the gene count is returned as a status value.
        return len(self.final_table)

    def is_done(self):
        # Every round runs in sequence through run_once, so run_many is not needed.
        return True


# ============================================================
# CLIENT
# ============================================================
class FedLimmaFLClient(FedlangEntity):
    def __init__(self, counts=None, design=None, name=None, **kwargs):
        super().__init__(**kwargs)
        if counts is not None:
            self.core = FedLimmaClient(counts, design,
                                       name=name or str(kwargs.get("id")))
        else:
            self.core = None

    # ROUND 1
    @pickle_io
    def local_filter_stats(self, _):
        return self.core.local_filter_stats(group_col="group")

    @pickle_io
    def apply_gene_filter(self, filter_result):
        self.core.apply_gene_filter(filter_result["keep_genes"])
        self.n_allzero = filter_result["n_allzero"]
        return None

    # ROUND 2
    @pickle_io
    def local_uq_factor(self, _):
        return self.core.local_uq_factor(self.n_allzero)

    @pickle_io
    def set_norm_factors(self, nf_dict):
        # The server sent {client_id: norm_factor}; take this client's entry.
        my_nf = nf_dict[self.id]
        self.core.set_norm_factors(my_nf)
        return None

    # ROUND 3
    @pickle_io
    def local_voom_stats(self, _):
        return self.core.local_voom_stats()

    @pickle_io
    def cache_beta0(self, beta0):
        self.core._beta_cache = beta0
        return None

    # ROUND 4
    @pickle_io
    def local_residuals(self, beta0):
        return self.core.local_residuals(beta0)

    @pickle_io
    def compute_weights(self, vfunc):
        self.core.compute_weights(vfunc)
        return None

    # ROUND 5
    @pickle_io
    def local_weighted_xtx_xty(self, _):
        return self.core.local_weighted_xtx_xty()

    @pickle_io
    def cache_beta_w(self, beta_w):
        self.core._beta_cache = beta_w
        return None

    # ROUND 6
    @pickle_io
    def local_weighted_ss(self, beta_w):
        return self.core.local_weighted_ss(beta_w)
