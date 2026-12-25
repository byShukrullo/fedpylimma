# Download the two mouse mammary gland datasets from recount3 and write their
# unfiltered read counts:
#   sheridan  GSE63310, SRP049824: basal, luminal progenitor (LP) and mature
#             luminal (ML) cells, three samples each
#   fu        GSE60450, SRP045534: basal and luminal cells at three stages,
#             two samples each
#
# Usage: Rscript 09_fetch_mammary.R DATA_DIR
# Set RECOUNT3_URL to use a mirror, see 01_fetch_counts.R.
suppressPackageStartupMessages({library(recount3); library(data.table)})

outdir <- commandArgs(trailingOnly = TRUE)[1]
dir.create(outdir, showWarnings = FALSE, recursive = TRUE)
url <- Sys.getenv("RECOUNT3_URL")
if (nzchar(url)) options(recount3_url = url)

fetch <- function(project) {
  rse <- create_rse_manual(project = project, project_home = "data_sources/sra",
                           organism = "mouse", annotation = "gencode_v23",
                           type = "gene")
  stopifnot(!anyNA(rse$recount_qc.star.average_mapped_length))
  list(counts = compute_read_counts(rse), title = rse$sra.sample_title,
       run = colnames(rse))
}

write_dataset <- function(name, counts, group) {
  print(table(group))
  cat(name, ":", nrow(counts), "genes, median library", median(colSums(counts)), "\n")
  fwrite(data.table(gene = rownames(counts), counts),
         file.path(outdir, paste0(name, "_readcounts.txt")), sep = "\t", scipen = 50)
  fwrite(data.frame(sample = colnames(counts), group = group),
         file.path(outdir, paste0(name, "_metadata.txt")), sep = "\t")
}

# Sheridan: titles are "LP, 10_6_5_11". Most samples were sequenced in two
# runs, which are summed. The mammosphere and CommaD-beta samples are left out.
x <- fetch("SRP049824")
use <- sub(",.*", "", x$title) %in% c("Basal", "LP", "ML")
sample <- make.names(gsub(", ", "_", x$title[use]))
counts <- t(rowsum(t(x$counts[, use]), sample))
write_dataset("sheridan", counts, sub("_.*", "", colnames(counts)))

# Fu: titles are "Luminal virgin #1", "Basal 18.5 dP #2", "Basal 2 dL #1".
x <- fetch("SRP045534")
stage <- ifelse(grepl("virgin", x$title), "Virgin",
                ifelse(grepl("dP", x$title), "Pregnant", "Lactating"))
write_dataset("fu", x$counts, paste(sub(" .*", "", x$title), stage, sep = "."))
