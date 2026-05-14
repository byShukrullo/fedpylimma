# fedpylimma

A federated implementation of the **limma-voom** workflow for differential expression analysis of bulk RNA-seq data, built on the [Flower](https://flower.ai/) framework.

> **Status:** Master's thesis software, validated on Bottomly (mouse) and TCGA-BRCA (human) two-group datasets. Manuscript in preparation.

---

## Overview

`fedpylimma` implements a **6-round federated protocol** that produces differential expression results mathematically equivalent to centralized `limma-voom`, while keeping raw count data at each client site.

The mathematical foundation is the additive decomposition of the weighted normal equations:

```
Global X'WX = Σₖ X'ₖWₖXₖ
Global X'WY = Σₖ X'ₖWₖYₖ
β̂ = (X'WX)⁻¹ X'WY
```

Only aggregated matrices are shared with the coordinating server — never raw counts.

### Position in the field

| | Flimma (2021) | FedPyDESeq2 (2024) | **fedpylimma (this work)** |
|---|---|---|---|
| Model | limma-voom | DESeq2 | **limma-voom** |
| FL framework | HyFed (R) | SubstraFL (Python) | **Flower (Python)** |
| Groups | 2 | 2 | **2 (current), 3 (roadmap)** |
| Organism | Human | Human | **Human + mouse** |

The roadmap target is a three-group mouse MASH design (Vehicle vs. Wild-Type vs. AIM-treated) — not addressed by any existing federated DEA tool.

---

## Architecture

The protocol runs **6 communication rounds**:

| Round | Client → Server | Server computes |
|-------|----------------|----------------|
| 1 | Local Q3, library sizes | Global UQ normalization factors |
| 2 | X'X, X'Y (unweighted) | β (unweighted) |
| 3 | SS residuals, fitted log-counts | Mean log-count, σ |
| 4 | X'WX, X'WY (weighted by voom trend) | β (weighted) |
| 5 | SS residuals (weighted) | σ² |
| 6 | — | eBayes moderation + BH correction |

The codebase is structured in **two layers**:

1. **`fedlimma_core.py`** — Pure-Python math (no networking). Used for Stage 1 direct runs and equivalence testing.
2. **`flower_client.py` + `flower_strategy.py`** — Flower wrapping with a custom 6-round `Strategy`. Runs as a local Ray simulation.

Both layers produce numerically identical results on the same inputs.

---

## Installation

Requires Python 3.10+. For the centralized R baseline (validation), R 4.0+ with `limma` and `edgeR` is also required.

```bash
git clone https://github.com/byShukrullo/fedpylimma.git
cd fedpylimma
python3.10 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

---

## File-by-file

### Core library

| File | Role |
|------|------|
| `fedlimma_core.py` | Math layer: `FedLimmaClient`, `FedLimmaServer`, `run_fedlimma()`, `bh_adjust`, `_VoomTrendFunc` |
| `flower_client.py` | `flwr.client.Client` wrapper around `FedLimmaClient` |
| `flower_strategy.py` | Custom 6-round Flower `Strategy` |

### Runners

| File | Role |
|------|------|
| `run_flower_simulation.py` | Ray-based local Flower runner (Stage 2) |
| `run_real_dataset.py` | Direct runner without Flower (Stage 1) |
| `test_federated_equivalence.py` | Self-test: pooled equals federated |

### Analysis and figures

| File | Role |
|------|------|
| `compare_two.py` | Pairwise concordance report |
| `compare_methods.py` | Cross-method comparison |
| `diagnose_divergence.py` | Side-by-side divergence diagnostics |
| `make_figures.py` | Thesis figure panel generation |
| `volcano_fedlimma.py` | Volcano plot (single method) |
| `volcano_grid.py` | Volcano plot grid (cross-method) |

---

## Validation

On both Bottomly (mouse, 2-group) and TCGA-BRCA (human, 2-group):

- **Stage 1 vs centralized R `limma-voom`:** logFC Pearson r ≈ 1.00, top-DEG Jaccard ≈ 1.00
- **Stage 2 vs Stage 1:** identical to numerical precision (Flower wrapping is faithful)

---

## License

MIT — see [LICENSE](LICENSE).

---

## Author

**Shukrullo Foziljonov**
Master's student, Biotechnology and Applied AI for Health
