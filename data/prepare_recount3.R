# Download TCGA-BRCA or Bottomly from recount3 and write the filtered count
# matrix and the metadata file that the scripts in this repository read.
#
# Usage: Rscript data/prepare_recount3.R brca|bottomly [OUTPUT_DIR] [readcounts|coverage]
#
# OUTPUT_DIR defaults to data/. "readcounts" (default) converts the recount3
# coverage to read counts with compute_read_counts(). "coverage" keeps the
# summed base-pair coverage, which earlier analyses used.
#
# Set RECOUNT3_URL to use another recount3 mirror.
suppressPackageStartupMessages({
  library(recount3)
  library(data.table)
})

args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 1) stop("give the dataset: brca or bottomly")
dataset <- match.arg(args[1], c("brca", "bottomly"))
outdir <- if (length(args) >= 2) args[2] else "data"
scale <- match.arg(if (length(args) >= 3) args[3] else "readcounts",
                   c("readcounts", "coverage"))
dir.create(outdir, showWarnings = FALSE, recursive = TRUE)
if (nzchar(Sys.getenv("RECOUNT3_URL"))) {
  options(recount3_url = Sys.getenv("RECOUNT3_URL"))
}

if (dataset == "brca") {
  rse <- create_rse_manual(project = "BRCA", project_home = "data_sources/tcga",
                           organism = "human", annotation = "gencode_v26", type = "gene")
  type <- rse$tcga.gdc_cases.samples.sample_type
  rse <- rse[, type %in% c("Primary Tumor", "Solid Tissue Normal")]
  group <- ifelse(rse$tcga.gdc_cases.samples.sample_type == "Primary Tumor",
                  "Tumor", "Normal")
  meta <- data.frame(sample = colnames(rse), condition = group,
                     barcode = rse$tcga.tcga_barcode)
  counts_file <- "brca_counts_cpmfilt.txt"
} else {
  rse <- create_rse_manual(project = "SRP004777", project_home = "data_sources/sra",
                           organism = "mouse", annotation = "gencode_v23", type = "gene")
  # The strain comes from the SRA sample title, e.g. "D2 lane 2 experiment 4".
  # It must not be inferred from the order of the runs, which alternates
  # between the strains.
  group <- sub(" .*", "", rse$sra.sample_title)
  stopifnot(group %in% c("B6", "D2"), sum(group == "B6") == 10, sum(group == "D2") == 11)
  meta <- data.frame(sample = colnames(rse), strain = group,
                     title = rse$sra.sample_title)
  counts_file <- "bottomly_counts_filtered.txt"
}

counts <- as.matrix(if (scale == "readcounts") compute_read_counts(rse)
                    else assay(rse, "raw_counts"))

# Keep genes with CPM >= 1 in at least as many samples as the smallest group.
cpm <- t(t(counts) / colSums(counts)) * 1e6
counts <- counts[rowSums(cpm >= 1) >= min(table(group)), ]

fwrite(data.table(gene = rownames(counts), counts), file.path(outdir, counts_file),
       sep = "\t", scipen = 50)
fwrite(meta, file.path(outdir, paste0(dataset, "_metadata.txt")), sep = "\t")
cat(dataset, ": ", nrow(counts), " genes, ", ncol(counts), " samples (",
    paste(names(table(group)), table(group), collapse = ", "), ")\n", sep = "")
