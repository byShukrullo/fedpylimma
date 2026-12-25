# Download TCGA-BRCA or Bottomly (SRP004777) from recount3 and write two
# CPM-filtered matrices for each: the coverage values used in the thesis and
# the read counts returned by recount3::compute_read_counts().
#
# Usage: Rscript 01_fetch_counts.R brca|bottomly DATA_DIR
# Set RECOUNT3_URL to use a mirror, e.g.
#   https://recount-opendata.s3.amazonaws.com/recount3/release
suppressPackageStartupMessages({library(recount3); library(data.table)})

args <- commandArgs(trailingOnly = TRUE)
dataset <- match.arg(args[1], c("brca", "bottomly"))
outdir <- args[2]
dir.create(outdir, showWarnings = FALSE, recursive = TRUE)
url <- Sys.getenv("RECOUNT3_URL")
if (nzchar(url)) options(recount3_url = url)

if (dataset == "brca") {
  rse <- create_rse_manual(project = "BRCA", project_home = "data_sources/tcga",
                           organism = "human", annotation = "gencode_v26",
                           type = "gene")
  type <- rse$tcga.gdc_cases.samples.sample_type
  rse <- rse[, type %in% c("Primary Tumor", "Solid Tissue Normal")]
  meta <- data.frame(
    sample = colnames(rse),
    condition = ifelse(rse$tcga.gdc_cases.samples.sample_type == "Primary Tumor",
                       "Tumor", "Normal"),
    barcode = rse$tcga.tcga_barcode,
    patient = rse$tcga.gdc_cases.submitter_id)
  group <- meta$condition
} else {
  rse <- create_rse_manual(project = "SRP004777", project_home = "data_sources/sra",
                           organism = "mouse", annotation = "gencode_v23",
                           type = "gene")
  strain <- sub(" .*", "", rse$sra.sample_title)   # "D2 lane 2 experiment 4"
  stopifnot(strain %in% c("B6", "D2"))
  # strain_thesis reproduces the labels used in the thesis, which follow the
  # run order (first ten runs B6). They disagree with the SRA titles for 8 of
  # the 21 samples and are kept only to reproduce the thesis numbers.
  strain_thesis <- ifelse(rank(colnames(rse)) <= 10, "B6", "D2")
  meta <- data.frame(sample = colnames(rse), strain = strain,
                     strain_thesis = strain_thesis,
                     title = rse$sra.sample_title,
                     experiment = rse$sra.experiment_acc)
  group <- strain
}
meta$avg_mapped_length <- rse$recount_qc.star.average_mapped_length
stopifnot(!anyNA(meta$avg_mapped_length))
cat(dataset, ":", nrow(rse), "genes,", ncol(rse), "samples\n")
print(table(group))
fwrite(meta, file.path(outdir, paste0(dataset, "_metadata.txt")), sep = "\t")

# Thesis filter: CPM >= 1 in at least as many samples as the smallest group.
cpm_filter <- function(m, group) {
  cpm <- t(t(m) / colSums(m)) * 1e6
  rowSums(cpm >= 1) >= min(table(group))
}

matrices <- list(coverage = assay(rse, "raw_counts"),
                 readcounts = compute_read_counts(rse))
summary <- rbindlist(lapply(names(matrices), function(scale) {
  m <- as.matrix(matrices[[scale]])
  keep <- cpm_filter(m, group)
  fwrite(data.table(gene = rownames(m)[keep], m[keep, ]),
         file.path(outdir, sprintf("%s_%s_cpmfilt.txt", dataset, scale)),
         sep = "\t", scipen = 50)
  data.table(dataset = dataset, scale = scale, genes_all = nrow(m),
             genes_nonzero = sum(rowSums(m) > 0),
             genes_sum_ge10 = sum(rowSums(m) >= 10), genes_kept = sum(keep),
             samples = ncol(m), median_library = median(colSums(m)))
}))
print(summary)
fwrite(summary, file.path(outdir, paste0(dataset, "_summary.csv")))
