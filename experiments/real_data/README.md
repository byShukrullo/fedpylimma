# Real-data experiments

Scripts behind the real-data results of the manuscript. All data come from
[recount3](https://rna.recount.bio) and are downloaded by the scripts; nothing
is stored here.

| Dataset | GEO or project | recount3 | Comparison |
|---|---|---|---|
| TCGA-BRCA | TCGA | BRCA | tumor and normal |
| Bottomly | GSE26024 | SRP004777 | D2 and B6 |
| Sheridan | GSE63310 | SRP049824 | basal, LP and ML cells, pairwise |
| Fu | GSE60450 | SRP045534 | cell type and stage, three comparisons |

    bash experiments/real_data/run_all.sh WORK_DIR [bottomly|brca|mammary|all]

If the default recount3 server cannot be reached, set `RECOUNT3_URL` to
`https://recount-opendata.s3.amazonaws.com/recount3/release`.

`coverage` and `bottomly-thesislabels` runs repeat the analysis with the
base-pair coverage and with the strain labels of the thesis. They are kept to
trace the difference from the thesis and are not used in the manuscript; see
`data/README.md`.

The simulation with known truth is in `experiments/simulation`.
