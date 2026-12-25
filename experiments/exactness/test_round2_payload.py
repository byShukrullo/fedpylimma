"""
test_round2_payload.py
=======================
Checks on what a client sends to the server:
    1. no payload in any round is as large as a genes x samples matrix
    2. round 2 carries one upper quartile per sample and nothing per gene
    3. the resulting normalization factors equal edgeR's upper-quartile
       formula computed on the pooled counts, with and without genes that
       have no reads at any site

Usage, from the repository root:
  PYTHONPATH=. python experiments/exactness/test_round2_payload.py
"""

import numpy as np
import pandas as pd

import fedlimma_core as core

G = 600
SITES = (7, 9, 12)      # samples per site, all larger than p * p = 4


def make_clients(n_allzero, seed=1):
    rng = np.random.default_rng(seed)
    n = sum(SITES)
    mu = np.exp(rng.normal(2.0, 2.0, size=G))[:, None] * rng.uniform(0.6, 1.5, n)
    counts = rng.negative_binomial(5, 5 / (5 + mu))
    counts[:n_allzero] = 0
    counts = pd.DataFrame(counts, index=[f"g{i}" for i in range(G)],
                          columns=[f"s{j}" for j in range(n)])
    design = pd.DataFrame({"intercept": 1, "group": np.arange(n) % 2},
                          index=counts.columns)
    edges = np.cumsum((0,) + SITES)
    clients = [core.FedLimmaClient(counts.iloc[:, a:b], design.iloc[a:b])
               for a, b in zip(edges[:-1], edges[1:])]
    return counts, clients


def pooled_uq_factors(counts):
    """edgeR calcNormFactors(method='upperquartile') on the pooled matrix."""
    x = counts.values[counts.values.sum(axis=1) > 0]
    q3 = np.percentile(x / x.sum(axis=0), 75, axis=0)
    return q3 / np.exp(np.log(q3).mean())


def record_payloads(clients):
    """Wrap every local_* method so that its return value is kept."""
    sent = []
    for c in clients:
        for name in [m for m in dir(c) if m.startswith("local_")]:
            def wrapped(*a, _f=getattr(c, name), _c=c, _n=name, **k):
                out = _f(*a, **k)
                sent.append((_n, _c.n_samples, out))
                return out
            setattr(c, name, wrapped)
    return sent


def test_no_payload_holds_a_sample_level_matrix():
    _, clients = make_clients(n_allzero=0)
    sent = record_payloads(clients)
    core.run_fedlimma(clients, ["intercept", "group"], min_total_count=0)
    assert len({name for name, _, _ in sent}) == 6
    for name, n_i, payload in sent:
        for key, value in payload.items():
            assert np.size(value) < G * n_i, f"{name} sends {key}"


def test_round2_sends_one_number_per_sample():
    _, clients = make_clients(n_allzero=0)
    for c in clients:
        payload = c.local_uq_factor(0)
        assert set(payload) == {"q3", "n"}
        assert payload["q3"].shape == (c.n_samples,)


def test_factors_match_pooled_edger_formula():
    for n_allzero in (0, 150):
        counts, clients = make_clients(n_allzero)
        core.run_fedlimma(clients, ["intercept", "group"], min_total_count=0)
        got = np.concatenate([c.norm_factors for c in clients])
        np.testing.assert_allclose(got, pooled_uq_factors(counts), rtol=1e-12)


if __name__ == "__main__":
    test_no_payload_holds_a_sample_level_matrix()
    test_round2_sends_one_number_per_sample()
    test_factors_match_pooled_edger_formula()
    print("PASS")
