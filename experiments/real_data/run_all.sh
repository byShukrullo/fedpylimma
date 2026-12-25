#!/usr/bin/env bash
# Rerun the real-data experiments of the manuscript. Needs R with recount3,
# limma, edgeR and data.table, and Python with the packages of the
# repository's requirements.txt.
#
# Usage: bash run_all.sh WORK_DIR [bottomly|brca|mammary|all]
# TCGA-BRCA needs about 6 GB of memory; its 20 seeds take 20-30 minutes.
#
# Optional, only with "all":
#   FLIMMA_DIR  clone of https://github.com/ozolotareva/flimma (used here:
#               commit e8b4280), for the comparison with Flimma
#   the figures and the timings need WORK_DIR/results/brca_readcounts/flower.csv
#   and fedlang.csv, written by the scripts in orchestration/
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$here/../.." && pwd)
work=$1; which=${2:-all}
data=$work/data; results=$work/results
export PYTHONPATH=$repo:$repo/experiments/robustness${PYTHONPATH:+:$PYTHONPATH}
export OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-1}

run() {   # dataset, scale
  python "$here/02_run_experiments.py" --dataset "$1" --scale "$2" --data "$data" --out "$results"
  Rscript "$here/03_run_limma.R" "$1" "$2" "$data" "$results"
}
seeds() {
  python "$here/02_run_experiments.py" --dataset "$1" --scale readcounts --data "$data" \
    --out "$results" --only-batch --seeds $(seq 1 20) --tag _seeds1-20
}

if [[ $which == bottomly || $which == all ]]; then
  Rscript "$here/01_fetch_counts.R" bottomly "$data"
  run bottomly readcounts; run bottomly coverage; run bottomly-thesislabels coverage
  seeds bottomly
fi
if [[ $which == brca || $which == all ]]; then
  Rscript "$here/01_fetch_counts.R" brca "$data"
  run brca readcounts; run brca coverage
  seeds brca
fi
if [[ $which == mammary || $which == all ]]; then
  Rscript "$here/09_fetch_mammary.R" "$data"
  python "$here/10_run_multigroup.py" "$data" "$results"
  Rscript "$here/11_multigroup_limma.R" "$data" "$results"
  python "$here/10_run_multigroup.py" "$data" "$results" --summarize
fi
if [[ $which != mammary ]]; then
  python "$here/04_summarize.py" "$results"
fi

if [[ $which == all && -n ${FLIMMA_DIR:-} ]]; then
  for dataset in bottomly brca; do
    python "$here/05_run_flimma.py" --flimma "$FLIMMA_DIR" --dataset "$dataset" \
      --data "$data" --out "$results" --work "$work/flimma"
  done
  python "$here/07_compare_flimma.py" "$results"
fi
# Run the timing step on an idle machine.
if [[ $which == all && -f $results/brca_readcounts/flower.csv && -f $results/brca_readcounts/fedlang.csv ]]; then
  python "$here/08_time_scaling.py" "$repo" "$data" "$results"
  python "$here/06_make_figures.py" "$results" "$work/figures"
fi
