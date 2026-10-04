# Datasets

No data files are committed to this repository. This file says where each
dataset comes from. Put the prepared files in this directory; `.gitignore`
keeps them out of version control.

## TCGA-BRCA

Human breast cancer, two groups, n = 1,241 (114 Solid Tissue Normal, 1,127
Primary Tumor), 22,321 genes after filtering.

Gene expression quantification in TCGA is open-access data and can be
downloaded from the NCI Genomic Data Commons at https://portal.gdc.cancer.gov
without an access request. The controlled-access tier covers raw sequencing
files (BAM, FASTQ), which are not needed here.

Expected files:

- `brca_counts_cpmfilt.txt` — genes by samples, tab separated, gene identifiers
  in the first column, sample barcodes in the header
- `brca_metadata.txt` — tab separated, sample barcodes in the first column, a
  `condition` column holding `Normal` or `Tumor`

## Bottomly

Mouse, two strains (B6 and D2), n = 21.

Published in Bottomly et al., and available from the ReCount project and from
GEO under accession GSE26024.

Expected files:

- `bottomly_counts_filtered.txt`
- `bottomly_metadata.txt` with a `strain` column holding `B6` or `D2`

## Sheridan et al.

Mouse mammary gland, three cell populations (Basal, LP, ML), n = 9.

Available from GEO under accession GSE63310. This is the dataset used in the
Bioconductor RNA-seq workflow of Law et al.

## Fu et al.

Mouse mammary gland, six groups (BV, BP, BL, LV, LP, LL), n = 12.

Available from GEO under accession GSE128462.

## File format

Every script in this repository expects the same two inputs:

- a counts file: tab separated, genes in rows, samples in columns, gene
  identifiers in the first column
- a metadata file: tab separated, sample identifiers in the first column, one
  column naming the group of each sample

The group column, the reference level and the treatment level are passed on the
command line with `--group-col`, `--reference` and `--treatment`, so the column
can be called anything.
