# Datasets

No data files are committed to this repository. This file says where each
dataset comes from. Put the prepared files in this directory; `.gitignore`
keeps them out of version control.

## TCGA-BRCA

Human breast cancer, two groups, n = 1,241 (114 Solid Tissue Normal, 1,127
Primary Tumor), 22,324 genes after filtering.

Obtained from [recount3](https://rna.recount.bio) (project `BRCA`, data source
`tcga`, GENCODE v26), which is open access:

    Rscript data/prepare_recount3.R brca

The samples come from 1,093 patients; 112 of them have both a normal and a
tumor sample.

Expected files:

- `brca_counts_cpmfilt.txt` — genes by samples, tab separated, gene identifiers
  in the first column, sample identifiers in the header
- `brca_metadata.txt` — tab separated, sample identifiers in the first column, a
  `condition` column holding `Normal` or `Tumor`

## Bottomly

Mouse, two strains, n = 21 (10 B6, 11 D2), 17,926 genes after filtering.

Published in Bottomly et al. (GEO accession GSE26024) and obtained from
recount3 (project `SRP004777`, GENCODE v23):

    Rscript data/prepare_recount3.R bottomly

The strain of each run is the first word of its SRA sample title:

| Strain | Runs |
|---|---|
| B6 | SRR099227 to SRR099233, SRR099237 to SRR099239 |
| D2 | SRR099223 to SRR099226, SRR099234 to SRR099236, SRR099240 to SRR099243 |

**Check older copies of `bottomly_metadata.txt`.** An earlier copy
(still on the `archive-old` branch) labels the first ten runs B6 and the other
eleven D2. This is wrong for eight samples: SRR099223 to SRR099226 are D2, and
SRR099233 and SRR099237 to SRR099239 are B6. Results computed with that file
have to be recomputed.

Expected files:

- `bottomly_counts_filtered.txt`
- `bottomly_metadata.txt` with a `strain` column holding `B6` or `D2`

## Read counts and coverage

The gene-level values stored by recount3 are base-pair coverage summed over
each gene, not read counts. `prepare_recount3.R` converts them with
`compute_read_counts()`. Earlier analyses used the coverage values; add
`data coverage` to the command to get that matrix, which has 22,321 genes for
TCGA-BRCA and 17,919 for Bottomly.

## Sheridan et al.

Mouse mammary gland, three cell populations (Basal, LP, ML), n = 9.

Available from GEO under accession GSE63310. This is the dataset used in the
Bioconductor RNA-seq workflow of Law et al.

## Fu et al.

Mouse mammary gland, six groups (BV, BP, BL, LV, LP, LL), n = 12.

Available from GEO under accession GSE60450.

## File format

Every script in this repository expects the same two inputs:

- a counts file: tab separated, genes in rows, samples in columns, gene
  identifiers in the first column
- a metadata file: tab separated, sample identifiers in the first column, one
  column naming the group of each sample

The group column, the reference level and the treatment level are passed on the
command line with `--group-col`, `--reference` and `--treatment`, so the column
can be called anything.
