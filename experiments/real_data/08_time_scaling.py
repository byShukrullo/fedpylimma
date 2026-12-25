#!/usr/bin/env python3
"""
Table S3: runtime and round-five message size against the number of clients.

Uses the partitions and the message-size formula of the repository's
scaling_benchmark.py, but keeps every repetition. All clients run one after
another in this process, so the runtime contains no network latency.

Usage: python 08_time_scaling.py REPO_DIR DATA_DIR RESULTS_DIR [REPS]
"""
import sys
from pathlib import Path

import pandas as pd

repo, data, results = map(Path, sys.argv[1:4])
reps = int(sys.argv[4]) if len(sys.argv) > 4 else 5
sys.path.insert(0, str(repo))
import scaling_benchmark as sb  # noqa: E402

REF, TRT = "Normal", "Tumor"
counts, g, _, _ = sb.load(data / "brca_readcounts_cpmfilt.txt", data / "brca_metadata.txt",
                          "condition", REF, TRT)
settings = ([("fixed total", k, sb.split_A(counts, g, REF, TRT, k)) for k in (2, 5, 10, 20)]
            + [("20 per client", k, sb.split_B(counts, g, REF, TRT, k)) for k in (2, 5, 8, 10)])
sb.run_once(sb.make_clients(counts, g, REF, TRT, settings[4][2]))   # warm up

rows = []
for rep in range(reps):   # repetitions in the outer loop, so slow drifts spread evenly
    for scenario, k, nodes in settings:
        assert len(nodes) == k
        clients = sb.make_clients(counts, g, REF, TRT, nodes)
        rows.append({"scenario": scenario, "clients": k, "samples_per_client": len(nodes[0]),
                     "total_samples": sum(map(len, nodes)), "rep": rep,
                     "runtime_s": sb.run_once(clients),
                     "summation_ms": sb.agg_time(clients) * 1e3,
                     "upload_mb": sb.comm_bytes(clients) / 1e6})
runs = pd.DataFrame(rows)
runs.to_csv(results / "timing_runs.csv", index=False)
keys = ["scenario", "clients", "samples_per_client", "total_samples", "upload_mb"]
summary = runs.groupby(keys, sort=False).agg(
    runtime_median=("runtime_s", "median"), runtime_min=("runtime_s", "min"),
    runtime_max=("runtime_s", "max"), summation_ms_median=("summation_ms", "median")).reset_index()
summary.to_csv(results / "summary_timing.csv", index=False)
print(summary.round(2).to_string())
