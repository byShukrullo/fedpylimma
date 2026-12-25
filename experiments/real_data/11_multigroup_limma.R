# R limma-voom for the comparisons of 10_run_multigroup.py: the samples of two
# groups, the CPM filter, upper-quartile normalization, voom() with its default LOWESS span and
# with the span of 0.5 that fedlimma_core.py uses.
#
# Usage: Rscript 11_multigroup_limma.R DATA_DIR RESULTS_DIR
suppressPackageStartupMessages({library(limma); library(edgeR); library(data.table)})
args <- commandArgs(trailingOnly = TRUE)
out <- file.path(args[2], "multigroup")

compare <- function(dataset, reference, treatment) {
  counts <- as.matrix(fread(file.path(args[1], paste0(dataset, "_readcounts.txt"))),
                      rownames = 1)
  meta <- fread(file.path(args[1], paste0(dataset, "_metadata.txt")))
  group <- meta$group[match(colnames(counts), meta$sample)]
  use <- group %in% c(reference, treatment)
  counts <- counts[, use]
  group <- group[use]
  cpm <- t(t(counts) / colSums(counts)) * 1e6
  counts <- counts[rowSums(cpm >= 1) >= min(table(group)), ]
  group <- as.integer(group == treatment)
  design <- model.matrix(~ group)
  dge <- calcNormFactors(DGEList(counts), method = "upperquartile")
  for (tag in c("R", "R_span05")) {
    v <- if (tag == "R") voom(dge, design)
         else voom(dge, design, span = 0.5, adaptive.span = FALSE)
    res <- topTable(eBayes(lmFit(v, design)), coef = "group", number = Inf,
                    sort.by = "none")
    fwrite(data.table(gene = rownames(res), res),
           file.path(out, sprintf("%s_%s_vs_%s_%s.csv", dataset, reference, treatment, tag)))
  }
}

compare("sheridan", "Basal", "LP")
compare("sheridan", "Basal", "ML")
compare("sheridan", "LP", "ML")
compare("fu", "Basal.Virgin", "Basal.Lactating")
compare("fu", "Luminal.Virgin", "Luminal.Lactating")
compare("fu", "Basal.Virgin", "Luminal.Virgin")
