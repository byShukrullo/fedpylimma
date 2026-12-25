# R limma-voom with upper-quartile normalization on the same matrices that
# 02_run_experiments.py used, including the perturbed ones (seed 42).
#
# voom() is run twice: with its defaults (files R_limma*.csv), where limma 3.66
# chooses the LOWESS span from the number of genes, and with the fixed span of
# 0.5 that fedlimma_core.py uses (files R_limma_span05*.csv).
#
# Usage: Rscript 03_run_limma.R DATASET SCALE DATA_DIR RESULTS_DIR
suppressPackageStartupMessages({library(limma); library(edgeR); library(data.table)})

args <- commandArgs(trailingOnly = TRUE)
dataset <- args[1]; scale <- args[2]
base <- sub("-.*", "", dataset)
out <- file.path(args[4], paste0(dataset, "_", scale))
group_col <- c(brca = "condition", bottomly = "strain",
               "bottomly-thesislabels" = "strain_thesis")[[dataset]]
treatment <- if (base == "brca") "Tumor" else "D2"

# perturbed coverage values can exceed the 32-bit integer range
read_counts <- function(path) {
  as.matrix(fread(path, integer64 = "double"), rownames = 1)
}

run_limma <- function(counts, design, file) {
  dge <- calcNormFactors(DGEList(counts), method = "upperquartile")
  for (span in c("default", "fixed")) {
    v <- if (span == "default") voom(dge, design)
         else voom(dge, design, span = 0.5, adaptive.span = FALSE)
    fit <- eBayes(lmFit(v, design))
    res <- topTable(fit, coef = "group", number = Inf, sort.by = "none")
    f <- if (span == "default") file else sub("R_limma", "R_limma_span05", file)
    fwrite(data.table(gene = rownames(res), res), file.path(out, f))
    cat(f, ":", nrow(res), "genes,", sum(res$adj.P.Val < 0.05), "DEGs, span",
        if (is.null(v$span)) 0.5 else v$span, "df.prior", fit$df.prior[1], "s2.prior", fit$s2.prior[1], "\n")
  }
}

counts <- read_counts(file.path(args[3], sprintf("%s_%s_cpmfilt.txt", base, scale)))
meta <- fread(file.path(args[3], paste0(base, "_metadata.txt")))
group <- as.integer(meta[[group_col]][match(colnames(counts), meta$sample)] == treatment)
run_limma(counts, model.matrix(~ group), "R_limma.csv")

for (comp in c("balanced", "mild", "strong")) {
  counts <- read_counts(file.path(out, sprintf("batched_%s.txt", comp)))
  sites <- fread(file.path(out, sprintf("batched_%s_sites.csv", comp)))
  stopifnot(identical(sites$sample, colnames(counts)))
  group <- sites$group
  site <- factor(sites$site)
  run_limma(counts, model.matrix(~ group + site), sprintf("R_limma_%s_group_site.csv", comp))
}
