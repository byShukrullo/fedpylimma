# Data

## Included in repository

| File | Size | Description |
|------|------|-------------|
| `bottomly_counts_filtered.txt` | 4.3 MB | Mouse striatum RNA-seq counts, B6 vs D2 strains (Bottomly et al., 2011) |
| `bottomly_metadata.txt` | 502 B | Sample annotations for Bottomly dataset |
| `brca_metadata.txt` | 70 KB | Sample annotations for TCGA-BRCA dataset |

The Bottomly dataset is sufficient for **end-to-end validation** of the federated pipeline. All examples in the main README use Bottomly by default.

## Excluded due to GitHub file size limits (>100 MB)

| File | Expected size | How to obtain |
|------|---------------|---------------|
| `brca_counts_filtered.txt` | ~283 MB | See instructions below |

### Obtaining the BRCA count matrix

The TCGA-BRCA bulk RNA-seq count matrix is publicly available from:

- [GDC Data Portal](https://portal.gdc.cancer.gov/)
- [recount3](https://rna.recount.bio/)
- The `TCGAbiolinks` R package

After downloading the raw count matrix, apply the filtering documented in the thesis (genes with ≥N counts in ≥M samples), and save the result at `data/brca_counts_filtered.txt`. The file should be tab-separated with genes as rows and samples as columns, matching the sample IDs in `brca_metadata.txt`.

## File formats

All count files: **rows = genes, columns = samples**, tab-separated, gene IDs in the first column.
All metadata files: tab-separated, with at minimum a sample-ID column and a group/condition column.
