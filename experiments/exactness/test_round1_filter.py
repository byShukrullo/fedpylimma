"""
test_round1_filter.py
======================
Checks on the gene filter of round 1:
    1. the federated filter keeps the genes that prefilter2.py keeps on the
       pooled matrix, also when a site lacks one of the groups
    2. a matrix that has already been filtered passes unchanged, so results
       computed on filtered matrices do not depend on the round-1 filter
    3. filtering in round 1 and filtering beforehand give the same table
    4. a client sends per-gene sums and group sizes, nothing per sample

Usage, from the repository root:
  PYTHONPATH=. python experiments/exactness/test_round1_filter.py
"""

import numpy as np
import pandas as pd

import fedlimma_core as core

COLS = ["intercept", "group"]


def make_data(seed=1, n_genes=3000, n=24):
    rng = np.random.default_rng(seed)
    mu = np.exp(rng.normal(2.0, 3.0, size=n_genes))[:, None] * rng.uniform(0.5, 2, n)
    counts = pd.DataFrame(rng.negative_binomial(5, 5 / (5 + mu)),
                          index=[f"g{i}" for i in range(n_genes)],
                          columns=[f"s{j}" for j in range(n)])
    design = pd.DataFrame({"intercept": 1, "group": (np.arange(n) >= 9).astype(int)},
                          index=counts.columns)
    return counts, design


def pooled_filter(counts, group):
    """The rule of prefilter2.py."""
    cpm = counts.values / counts.values.sum(axis=0) * 1e6
    smallest = np.unique(group, return_counts=True)[1].min()
    return counts.index[(cpm >= 1).sum(axis=1) >= smallest].tolist()


def split(counts, design, site_of):
    return [core.FedLimmaClient(counts.loc[:, site_of == s], design.loc[site_of == s])
            for s in np.unique(site_of)]


def partitions(design):
    rng = np.random.default_rng(0)
    n = len(design)
    yield np.zeros(n, dtype=int)
    yield rng.integers(0, 3, n)
    # site 0 has no samples of the reference group
    one_group = rng.integers(1, 3, n)
    one_group[np.where(design["group"] == 1)[0][:6]] = 0
    yield one_group


def federated_filter(clients):
    server = core.FedLimmaServer(COLS)
    return server.aggregate_filter([c.local_filter_stats("group") for c in clients])


def test_same_genes_as_pooled_filter():
    for seed in range(5):
        counts, design = make_data(seed)
        expected = pooled_filter(counts, design["group"])
        assert 0 < len(expected) < len(counts)
        for site_of in partitions(design):
            assert federated_filter(split(counts, design, site_of)) == expected


def test_filtered_matrix_passes_unchanged():
    counts, design = make_data()
    filtered = counts.loc[pooled_filter(counts, design["group"])]
    for site_of in partitions(design):
        assert federated_filter(split(filtered, design, site_of)) == filtered.index.tolist()


def test_same_table_as_filtering_beforehand():
    counts, design = make_data()
    filtered = counts.loc[pooled_filter(counts, design["group"])]
    for site_of in partitions(design):
        a, _ = core.run_fedlimma(split(counts, design, site_of), COLS)
        b, _ = core.run_fedlimma(split(filtered, design, site_of), COLS, min_cpm=0)
        pd.testing.assert_frame_equal(a, b, check_exact=True)


def test_payload_is_not_per_sample():
    counts, design = make_data()
    for client in split(counts, design, np.arange(len(design)) % 3):
        sent = client.local_filter_stats("group")
        assert set(sent) == {"gene_names", "n_cpm", "group_sizes", "total_count", "n_samples"}
        assert sent["n_cpm"].shape == sent["total_count"].shape == (len(counts),)
        assert len(sent["group_sizes"]) == 2


if __name__ == "__main__":
    test_same_genes_as_pooled_filter()
    test_filtered_matrix_passes_unchanged()
    test_same_table_as_filtering_beforehand()
    test_payload_is_not_per_sample()
    print("PASS")
