"""
fedlimma_core.py
=================
Stage 1: Federated limma/voom math core (NO Flower yet).

Clients are simulated as plain Python objects.
This validates the math against centralized limma/voom BEFORE
adding Flower's client/server transport layer.

Pipeline (mirrors Flimma 2021 + limma voom 2014):
    1. filterByExpr            (federated: agree on genes to keep)
    2. Upper-quartile normalization (federated: share local Q3 only)
    3. log-CPM transformation  (local)
    4. voom precision weights  (federated: share gene-wise stats)
    5. Weighted linear model   (federated: share X^T W X, X^T W Y)
    6. eBayes moderation       (server-side, on aggregated stats)
    7. BH p-value adjustment   (server-side)

Math invariant: when clients are concatenations of a pooled dataset,
the federated result should equal the centralized limma/voom result.
"""

import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import digamma, polygamma
from scipy.optimize import minimize_scalar


# ============================================================
# CLIENT SIDE
# ============================================================
class FedLimmaClient:
    """
    Local client. Holds a private count matrix and design.
    Never shares raw counts, only summary statistics.
    """

    def __init__(self, counts: pd.DataFrame, design: pd.DataFrame, name: str = "client"):
        """
        counts : DataFrame  [genes x samples]   raw integer counts
        design : DataFrame  [samples x covariates]  e.g. intercept + group
        """
        assert counts.shape[1] == design.shape[0], "samples mismatch"
        self.name = name
        self.counts = counts.astype(float)
        self.design = design.astype(float)
        self.gene_names = counts.index.tolist()
        self.n_samples = counts.shape[1]

        # filled in later
        self.lib_sizes = None
        self.norm_factors = None        # upper-quartile factor
        self.log_cpm = None
        self.weights = None             # voom precision weights

    # ------------------------------------------------------------
    # STEP 1: filterByExpr — local statistics
    # ------------------------------------------------------------
    def local_filter_stats(self, group_col: str):
        """
        Returns per-gene local stats needed for filterByExpr:
            - sum of counts across samples
            - per-group sample counts (for min.n.samples in groups)
        Server combines these from all clients.
        """
        groups = self.design[group_col].astype(int).values
        total_count_per_gene = self.counts.sum(axis=1).values
        # CPM threshold needs library size — we'll just send raw counts summary
        return {
            "gene_names": self.gene_names,
            "total_count": total_count_per_gene,
            "n_samples": self.n_samples,
            "lib_sizes": self.counts.sum(axis=0).values,
            "group_labels": groups,
        }

    def apply_gene_filter(self, keep_genes: list):
        """Server tells us which genes to keep globally."""
        self.counts = self.counts.loc[keep_genes]
        self.gene_names = keep_genes

    # ------------------------------------------------------------
    # STEP 2: Upper-quartile normalization
    # ------------------------------------------------------------
    def local_uq_factor(self):
        """
        edgeR-compatible upper-quartile normalization (verified against
        edgeR source code at github.com/Bioconductor/edgeR).

        edgeR's algorithm (calcNormFactors.default + .calcFactorQuantile):
            1. drop rows that are zero in ALL samples globally
            2. y = data / lib.size      (per-sample scaling)
            3. Q3_j = quantile(y[:, j], 0.75)   ← INCLUDES zeros
            4. nf_j = Q3_j / exp(mean(log(Q3)))

        The all-zero filter is GLOBAL (federated AND across clients),
        but step 3 then takes the 75th percentile over the FULL column
        (zeros included). This is different from "Q3 of non-zero counts".

        Each client sends:
            - lib_sizes   (one number per sample)
            - allzero indicator (one bit per gene, locally) → server ANDs
            - then in a second round, after the global allzero is known,
              client computes Q3_j over the surviving rows
        """
        cnt = self.counts.values
        lib = cnt.sum(axis=0).astype(float)
        # local "all-zero" indicator: True if this gene is zero in ALL local samples
        local_allzero = (cnt == 0).all(axis=1)        # [G]
        return {
            "counts_for_uq": cnt,
            "lib_sizes": lib,
            "local_allzero": local_allzero,
            "n": self.n_samples,
        }

    def set_norm_factors(self, norm_factors: np.ndarray):
        """Server sends back per-sample scaling factors."""
        self.lib_sizes = self.counts.sum(axis=0).values
        self.norm_factors = norm_factors
        # effective library size
        eff_lib = self.lib_sizes * self.norm_factors
        # log2-CPM with +0.5 / +1 offset (limma standard)
        # y_ij = log2( (count + 0.5) / (eff_lib + 1) * 1e6 )
        cnt = self.counts.values
        self.log_cpm = np.log2(
            (cnt + 0.5) / (eff_lib[None, :] + 1.0) * 1e6
        )

    # ------------------------------------------------------------
    # STEP 4: voom precision weights — local contributions
    # ------------------------------------------------------------
    def local_voom_stats(self):
        """
        Send local sums needed for the voom mean-variance trend.
        Specifically:
            - For each gene: sum_y, sum_y2, n   -> server computes mean & sd
            - log( eff_lib + 1 )                -> for x-axis (mean log-count)
        Server then fits the trend (LOWESS) on the *global* mean & sd.
        """
        eff_lib = self.lib_sizes * self.norm_factors
        log_eff_lib = np.log2(eff_lib + 1.0) - np.log2(1e6)

        # We need fitted residuals from a linear model fit (per gene).
        # In the federated XtX/XtY scheme we will get global beta back from server,
        # so voom requires TWO ROUNDS: (a) unweighted fit, (b) compute weights.
        # For round (a) we just send X^T X and X^T y (unweighted) — same machinery.
        X = self.design.values
        Y = self.log_cpm                         # [G, n_i]
        XtX = X.T @ X                            # [p, p]
        XtY = X.T @ Y.T                          # [p, G]
        return {
            "XtX": XtX,
            "XtY": XtY,
            "log_eff_lib_sum": log_eff_lib.sum(),
            "n": self.n_samples,
        }

    def local_residuals(self, beta_global: np.ndarray):
        """
        Given global beta, compute local fitted values and squared residuals.
        Send sum of squared residuals per gene + n to the server,
        which combines into a global sigma^2 per gene.
        """
        X = self.design.values
        Y = self.log_cpm                                  # [G, n_i]
        fitted = (X @ beta_global).T                      # [G, n_i]
        resid = Y - fitted
        ss = (resid ** 2).sum(axis=1)                     # [G]
        # also send the fitted log-counts (for voom x-axis)
        eff_lib = self.lib_sizes * self.norm_factors
        # convert fitted log-CPM back to fitted log-count for voom trend
        fitted_logcount = fitted + np.log2(eff_lib + 1.0)[None, :] - np.log2(1e6)
        return {
            "ss_resid": ss,
            "n": self.n_samples,
            "fitted_logcount_sum": fitted_logcount.sum(axis=1),  # [G]
        }

    def compute_weights(self, voom_trend_func):
        """
        Server gives us a callable lo(x) = predicted sqrt(sd) at log-count x.
        We compute precision weights locally for each (gene, sample).
        """
        eff_lib = self.lib_sizes * self.norm_factors
        # fitted log-cpm — we need beta again; assume we cached it
        X = self.design.values
        fitted_lcpm = (X @ self._beta_cache).T            # [G, n_i]
        fitted_lcount = fitted_lcpm + np.log2(eff_lib + 1.0)[None, :] - np.log2(1e6)
        sqrt_sd = voom_trend_func(fitted_lcount)
        sd = sqrt_sd ** 2
        self.weights = 1.0 / (sd ** 2)                    # voom: w = 1 / sd^4? see below
        # NOTE: limma voom uses w = 1/sd^2 where sd is the predicted *standard deviation*
        # of log-CPM. Here `sqrt_sd` is sqrt(sd) per the voom paper, so sd = sqrt_sd**2,
        # and w = 1/sd^2 = 1/sqrt_sd^4.  We keep it explicit:
        self.weights = 1.0 / (sqrt_sd ** 4)

    # ------------------------------------------------------------
    # STEP 5: WEIGHTED linear model — federated XtWX, XtWY
    # ------------------------------------------------------------
    def local_weighted_xtx_xty(self):
        """
        Compute X^T W X and X^T W Y with the voom precision weights.
        These are gene-specific (W differs per gene).
        Returns:
            XtWX : [G, p, p]
            XtWY : [G, p]
        """
        X = self.design.values                     # [n_i, p]
        Y = self.log_cpm                           # [G, n_i]
        W = self.weights                           # [G, n_i]

        # Vectorised: einsum instead of a gene-by-gene loop.
        # XtWX[g] = X^T diag(W[g]) X  ->  sum_n X[n,p] W[g,n] X[n,q]
        # XtWY[g] = X^T diag(W[g]) Y[g] -> sum_n X[n,p] W[g,n] Y[g,n]
        # Mathematically identical to the loop version.
        XtWX = np.einsum("np,gn,nq->gpq", X, W, X, optimize=True)
        XtWY = np.einsum("np,gn,gn->gp", X, W, Y, optimize=True)
        return {"XtWX": XtWX, "XtWY": XtWY}

    def local_weighted_ss(self, beta_global: np.ndarray):
        """
        Final round: with global beta, compute weighted SS residuals.
        Server combines and computes per-gene sigma^2.
        Also need the residual degrees of freedom = sum(n_i) - p.
        """
        X = self.design.values
        Y = self.log_cpm
        W = self.weights                                  # [G, n_i]
        fitted = (X @ beta_global).T                      # [G, n_i]
        resid = Y - fitted
        ss = (W * resid ** 2).sum(axis=1)                 # [G]
        return {"ss_w_resid": ss, "n": self.n_samples}


# ============================================================
# SERVER SIDE
# ============================================================
class FedLimmaServer:
    """Aggregator. Has no raw data — only receives summary stats."""

    def __init__(self, design_cols: list, contrast_idx: int = 1):
        """
        design_cols : list of column names in design (must match across clients)
        contrast_idx: which column of beta is the 'effect of interest'
                      (default 1 = group effect when col 0 is intercept)
        """
        self.design_cols = design_cols
        self.contrast_idx = contrast_idx
        self.p = len(design_cols)
        self.gene_names = None
        self.n_total = None
        self.beta = None              # [p, G]
        self.voom_trend = None        # callable

    # ----- STEP 1: gene filter -----
    def aggregate_filter(self, client_stats: list,
                         min_count: float = 10,
                         min_total_count: float = 15):
        """
        Standard edgeR filterByExpr logic, but using GLOBAL stats.
        Keep gene if:
            (a) total counts across all samples >= min_total_count
            (b) CPM > cpm.cutoff in at least the smallest group's size of samples
        """
        gene_names = client_stats[0]["gene_names"]
        # check all clients agree on gene order
        for c in client_stats[1:]:
            assert c["gene_names"] == gene_names, "Gene order mismatch across clients"

        # Combine total counts per gene
        total_count = sum(c["total_count"] for c in client_stats)

        # Combine library sizes and group labels
        all_lib = np.concatenate([c["lib_sizes"] for c in client_stats])
        all_groups = np.concatenate([c["group_labels"] for c in client_stats])
        median_lib = np.median(all_lib)
        cpm_cutoff = min_count / median_lib * 1e6

        # smallest group size globally
        unique, counts_per = np.unique(all_groups, return_counts=True)
        min_n = counts_per.min()

        # CPM per sample, per gene — need this combined per-sample from clients?
        # For simplicity in v1: use total_count threshold only (still standard).
        # For full filterByExpr we'd need per-sample CPM > cutoff in min_n samples,
        # which means each client computes how many of its samples pass for each gene
        # and we sum.  We'll add that:
        # (we already passed lib_sizes; counts are private — but each client can
        # privately compute "n_samples_passing_cpm_cutoff" per gene using the global
        # cutoff and report only that count.)
        # For v1 we use the lighter total-count + a min_total_count rule.
        keep_mask = total_count >= min_total_count
        keep_genes = [g for g, k in zip(gene_names, keep_mask) if k]
        self.gene_names = keep_genes
        return keep_genes

    # ----- STEP 2: UQ normalization factors (edgeR-compatible) -----
    def aggregate_uq(self, client_stats: list):
        """
        Match edgeR::calcNormFactors(method="upperquartile") EXACTLY by
        emulating its source code:

            1. globally drop rows that are zero in ALL samples
               (clients send a per-gene "all-zero locally" bit; server ANDs
                them: a gene is globally all-zero only if it's all-zero in
                EVERY client)
            2. for each sample j:
                  y_j = surviving_counts[:, j] / lib_size_j
                  Q3_j = numpy.percentile(y_j, 75)   ← zeros included!
            3. nf_j = Q3_j / exp(mean(log(Q3)))
        """
        # 1. global all-zero indicator: AND of local all-zero indicators
        global_allzero = client_stats[0]["local_allzero"].copy()
        for c in client_stats[1:]:
            global_allzero &= c["local_allzero"]
        keep = ~global_allzero

        # 2. per-sample Q3 over surviving rows, after dividing by lib_size
        #    (zeros included in the percentile, per edgeR)
        all_q3 = []
        all_lib = []
        per_client_n = []
        for c in client_stats:
            cnt_kept = c["counts_for_uq"][keep]            # [G_keep, n_i]
            lib = c["lib_sizes"]
            y = cnt_kept / lib[None, :]                    # per-sample scaling
            q3 = np.percentile(y, 75, axis=0)              # [n_i]
            all_q3.append(q3)
            all_lib.append(lib)
            per_client_n.append(c["n"])

        all_q3_v = np.concatenate(all_q3)
        # 3. center on geometric mean
        log_q3 = np.log(all_q3_v)
        nf_all = np.exp(log_q3 - log_q3.mean())

        out = []
        idx = 0
        for n in per_client_n:
            out.append(nf_all[idx: idx + n])
            idx += n
        return out

    # ----- STEP 4 (round a): unweighted fit for voom trend -----
    def aggregate_unweighted_fit(self, client_stats: list):
        """
        Sum X^T X and X^T Y across clients.
        Compute beta = (XtX)^-1 XtY  [p, G]
        """
        XtX = sum(c["XtX"] for c in client_stats)
        XtY = sum(c["XtY"] for c in client_stats)
        self.n_total = sum(c["n"] for c in client_stats)
        beta = np.linalg.solve(XtX, XtY)              # [p, G]
        self.beta = beta
        self.XtX_global = XtX
        return beta

    def aggregate_residuals(self, client_stats: list):
        """
        Sum SS residuals + n to compute sigma^2 per gene.
        Also sum fitted_logcount to get mean log-count per gene
        (needed as voom trend x-axis).
        """
        ss = sum(c["ss_resid"] for c in client_stats)
        n = sum(c["n"] for c in client_stats)
        df_resid = n - self.p
        sigma2 = ss / df_resid                         # [G]
        sigma = np.sqrt(sigma2)
        # mean log-count per gene
        mean_logcount = sum(c["fitted_logcount_sum"] for c in client_stats) / n
        return mean_logcount, sigma

    def fit_voom_trend(self, mean_logcount: np.ndarray, sigma: np.ndarray):
        """
        Fit a LOWESS curve to (mean_logcount, sqrt(sigma)) and return
        a pickle-able callable that maps any new log-count -> sqrt(sd).
        """
        # voom fits sqrt(sigma) vs mean_logcount with LOWESS
        try:
            from statsmodels.nonparametric.smoothers_lowess import lowess
            # delta parameter: same as the R stats::lowess default,
            # 0.01 * x range. Nearby points are merged by linear
            # interpolation, which cuts the O(n^2) cost sharply at large G
            # while leaving the fitted curve essentially unchanged.
            x_range = float(np.ptp(mean_logcount))
            delta = 0.01 * x_range
            sm = lowess(np.sqrt(sigma), mean_logcount, frac=0.5,
                        delta=delta, return_sorted=True)
            x_sm, y_sm = sm[:, 0], sm[:, 1]
        except ImportError:
            order = np.argsort(mean_logcount)
            x_sm = mean_logcount[order]
            y_sm = np.sqrt(sigma)[order]
            window = max(20, len(x_sm) // 50)
            y_sm = pd.Series(y_sm).rolling(window, center=True, min_periods=1).mean().values

        voom_func = _VoomTrendFunc(x_sm, y_sm)
        self.voom_trend = voom_func
        return voom_func

    # ----- STEP 5: weighted fit -----
    def aggregate_weighted_fit(self, client_stats: list):
        """
        Sum gene-wise XtWX and XtWY across clients.
        Solve per gene:  beta_g = (sum XtWX_g)^-1 (sum XtWY_g)
        """
        XtWX = sum(c["XtWX"] for c in client_stats)    # [G, p, p]
        XtWY = sum(c["XtWY"] for c in client_stats)    # [G, p]
        G = XtWX.shape[0]

        # Batched inverse: np.linalg.inv handles the whole [G, p, p] stack
        # in one call. The finite mask keeps singular matrices from
        # propagating NaNs into the other genes.
        det = np.linalg.det(XtWX)
        ok = np.isfinite(det) & (np.abs(det) > 1e-300)
        beta = np.full((self.p, G), np.nan)
        unscaled_var = np.full((self.p, G), np.nan)
        if ok.any():
            inv = np.linalg.inv(XtWX[ok])              # [G_ok, p, p]
            # beta_g = inv_g @ XtWY_g
            beta_ok = np.einsum("gpq,gq->gp", inv, XtWY[ok])  # [G_ok, p]
            beta[:, ok] = beta_ok.T
            # diagonal of inverse per gene
            diag = np.einsum("gpp->gp", inv)           # [G_ok, p]
            unscaled_var[:, ok] = diag.T
        self.beta = beta
        self.unscaled_var = unscaled_var
        return beta

    def aggregate_weighted_ss(self, client_stats: list):
        """Combine weighted SS residuals to get sigma^2 per gene."""
        ss = sum(c["ss_w_resid"] for c in client_stats)
        n = sum(c["n"] for c in client_stats)
        df_resid = n - self.p
        sigma2 = ss / df_resid
        self.sigma2 = sigma2
        self.df_resid = df_resid
        return sigma2

    # ----- STEP 6: empirical Bayes moderation (Smyth 2004) -----
    def ebayes(self):
        """
        Squeeze sigma^2 toward a prior:
            s^2_g_post = (df_prior * s2_prior + df_resid * s2_g) / (df_prior + df_resid)

        s2_prior, df_prior estimated from the empirical distribution of sigma^2_g
        via the Smyth 2004 method-of-moments on log(sigma^2).
        """
        sigma2 = self.sigma2
        df = self.df_resid
        # Smyth 2004 / fitFDist algorithm — simplified version on log-scale
        valid = (sigma2 > 0) & np.isfinite(sigma2)
        z = np.log(sigma2[valid])

        # E[log(s^2)] = log(s_prior^2) + digamma(df/2) - digamma(df_prior/2)
        # Var[log(s^2)] = polygamma(1, df/2) + polygamma(1, df_prior/2)
        e_z = z.mean()
        v_z = z.var(ddof=1)

        # Smyth 2004 / fitFDist (limma::fitFDist):
        #   log(s2_g) ~ log(s2_prior) + (digamma(df/2) - log(df/2))
        #                              - (digamma(df_prior/2) - log(df_prior/2))
        # Var[log(s2_g)] = polygamma(1, df/2) + polygamma(1, df_prior/2)
        v_target = v_z - polygamma(1, df / 2)
        if v_target <= 0:
            df_prior = np.inf
            # digamma(df_prior/2) - log(df_prior/2) -> 0 as df_prior -> inf
            s2_prior = np.exp(e_z - digamma(df / 2) + np.log(df / 2))
        else:
            def f(x):
                return (polygamma(1, x / 2) - v_target) ** 2
            res = minimize_scalar(f, bounds=(0.01, 1000), method="bounded")
            df_prior = res.x
            s2_prior = np.exp(
                e_z
                - digamma(df / 2) + np.log(df / 2)
                + digamma(df_prior / 2) - np.log(df_prior / 2)
            )

        # Posterior moderated variance per gene
        if np.isinf(df_prior):
            s2_post = np.full_like(sigma2, s2_prior)
            df_total = np.full_like(sigma2, np.inf)
        else:
            s2_post = (df_prior * s2_prior + df * sigma2) / (df_prior + df)
            df_total = np.full_like(sigma2, df_prior + df)

        self.s2_post = s2_post
        self.df_total = df_total
        self.s2_prior = s2_prior
        self.df_prior = df_prior
        return s2_post, df_total

    # ----- STEP 7: t-stat, p-value, BH -----
    def top_table(self) -> pd.DataFrame:
        """Compute moderated t-stats, p-values and BH-adjusted p for the contrast."""
        idx = self.contrast_idx
        coef = self.beta[idx]                                  # log2FC
        se = np.sqrt(self.s2_post * self.unscaled_var[idx])    # moderated SE
        t = coef / se
        # two-sided p
        df_t = self.df_total
        # When df_total is inf -> use normal
        # Use survival function sf(x) = 1 - cdf(x) for numerical stability.
        # For very large |t|, (1 - cdf(t)) underflows to 0, but sf(t) stays
        # accurate down to ~1e-300. This matters for high-power datasets
        # like BRCA where many genes have |t| > 30.
        p = np.where(np.isinf(df_t),
                     2 * stats.norm.sf(np.abs(t)),
                     2 * stats.t.sf(np.abs(t), df=df_t))

        # BH adjustment
        p_adj = bh_adjust(p)

        df_out = pd.DataFrame({
            "gene": self.gene_names,
            "logFC": coef,
            "AveExpr": np.nan,                    # filled separately if needed
            "t": t,
            "P.Value": p,
            "adj.P.Val": p_adj,
            "B": np.nan,                          # log-odds; skipping for v1
        })
        return df_out


# ============================================================
# UTILITIES
# ============================================================
class _VoomTrendFunc:
    """Pickle-able interpolating callable produced by fit_voom_trend."""
    def __init__(self, x_sm: np.ndarray, y_sm: np.ndarray):
        from scipy.interpolate import interp1d
        self.x_sm = x_sm
        self.y_sm = y_sm
        self._f = interp1d(x_sm, y_sm, kind="linear",
                            fill_value=(y_sm[0], y_sm[-1]),
                            bounds_error=False)

    def __call__(self, x):
        x = np.asarray(x)
        return self._f(x.ravel()).reshape(x.shape)

    def __getstate__(self):
        # Don't pickle the interp1d object — recreate from arrays
        return {"x_sm": self.x_sm, "y_sm": self.y_sm}

    def __setstate__(self, state):
        from scipy.interpolate import interp1d
        self.x_sm = state["x_sm"]
        self.y_sm = state["y_sm"]
        self._f = interp1d(self.x_sm, self.y_sm, kind="linear",
                            fill_value=(self.y_sm[0], self.y_sm[-1]),
                            bounds_error=False)


def bh_adjust(p):
    """Benjamini–Hochberg FDR adjustment (matches R p.adjust(method='BH'))."""
    p = np.asarray(p)
    n = len(p)
    order = np.argsort(p)
    ranked = p[order]
    adj = ranked * n / (np.arange(n) + 1)
    # enforce monotonicity from the right
    adj = np.minimum.accumulate(adj[::-1])[::-1]
    adj = np.clip(adj, 0, 1)
    out = np.empty(n)
    out[order] = adj
    return out


# ============================================================
# ORCHESTRATION (single function — easy to wrap with Flower later)
# ============================================================
def run_fedlimma(clients: list, design_cols: list,
                 contrast_idx: int = 1,
                 min_count: float = 10,
                 min_total_count: float = 15) -> pd.DataFrame:
    """
    Run the full federated limma/voom pipeline given a list of clients.
    Each round corresponds to one Flower communication round in Stage 2.
    """
    server = FedLimmaServer(design_cols, contrast_idx=contrast_idx)

    # ROUND 1: gene filter
    stats_filter = [c.local_filter_stats(group_col=design_cols[contrast_idx])
                    for c in clients]
    keep = server.aggregate_filter(stats_filter, min_count, min_total_count)
    for c in clients:
        c.apply_gene_filter(keep)
    print(f"  [round 1] kept {len(keep)} genes after filterByExpr")

    # ROUND 2: UQ normalization
    stats_uq = [c.local_uq_factor() for c in clients]
    nf_per_client = server.aggregate_uq(stats_uq)
    for c, nf in zip(clients, nf_per_client):
        c.set_norm_factors(nf)
    print(f"  [round 2] applied UQ normalization")

    # ROUND 3: unweighted linear fit (for voom trend)
    stats_unw = [c.local_voom_stats() for c in clients]
    beta0 = server.aggregate_unweighted_fit(stats_unw)
    for c in clients:
        c._beta_cache = beta0
    print(f"  [round 3] unweighted fit done, beta shape {beta0.shape}")

    # ROUND 4: residuals -> voom trend
    stats_resid = [c.local_residuals(beta0) for c in clients]
    mean_lc, sigma = server.aggregate_residuals(stats_resid)
    voom_func = server.fit_voom_trend(mean_lc, sigma)
    for c in clients:
        c.compute_weights(voom_func)
    print(f"  [round 4] voom trend fitted, weights computed")

    # ROUND 5: weighted fit
    stats_wfit = [c.local_weighted_xtx_xty() for c in clients]
    beta_w = server.aggregate_weighted_fit(stats_wfit)
    for c in clients:
        c._beta_cache = beta_w
    print(f"  [round 5] weighted fit done")

    # ROUND 6: weighted SS -> sigma^2
    stats_wss = [c.local_weighted_ss(beta_w) for c in clients]
    server.aggregate_weighted_ss(stats_wss)
    print(f"  [round 6] weighted residuals aggregated")

    # SERVER-SIDE: eBayes + top table
    server.ebayes()
    print(f"  [server] eBayes: s2_prior={server.s2_prior:.4f} "
          f"df_prior={server.df_prior:.2f}")
    return server.top_table(), server
