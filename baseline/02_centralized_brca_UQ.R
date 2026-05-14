# ============================================================
# 02_centralized_brca_UQ.R
# Centralized limma/voom DEA on BRCA (Tumor vs Normal) using
# upper-quartile normalization, to match the federated FedLimma.
# ============================================================

suppressPackageStartupMessages({
  library(limma)
  library(edgeR)
})

cat("Loading BRCA data...\n")

counts <- read.table("data/brca_counts_filtered.txt",
                     header = TRUE, row.names = 1, sep = "\t",
                     check.names = FALSE)

meta <- read.table("data/brca_metadata.txt",
                   header = TRUE, row.names = 1, sep = "\t",
                   check.names = FALSE)

# Align sample order with counts
common <- intersect(colnames(counts), rownames(meta))
counts <- counts[, common]
meta   <- meta[common, , drop = FALSE]

# condition is "Tumor" / "Normal"
group <- factor(meta$condition, levels = c("Normal", "Tumor"))

cat("Samples:", length(common),
    "| Normal:", sum(group == "Normal"),
    "| Tumor:",  sum(group == "Tumor"), "\n")
cat("Genes (input):", nrow(counts), "\n")

# Design: intercept + groupTumor (to match FedLimma's design matrix)
design_mat <- model.matrix(~ group)

dge <- DGEList(counts = counts, group = group)
dge <- calcNormFactors(dge, method = "upperquartile")

v   <- voom(dge, design_mat, plot = FALSE)
fit <- lmFit(v, design_mat)
fit <- eBayes(fit)

res_limma <- topTable(fit, coef = "groupTumor", number = Inf, sort.by = "none")
res_limma$gene_id <- rownames(res_limma)

names(res_limma)[names(res_limma) == "logFC"]     <- "log2FoldChange"
names(res_limma)[names(res_limma) == "P.Value"]   <- "pvalue"
names(res_limma)[names(res_limma) == "adj.P.Val"] <- "padj"

write.csv(res_limma,
          "results/brca_limma_UQ_centralized_results.csv",
          row.names = FALSE)

n_p   <- sum(!is.na(res_limma$padj) & res_limma$padj < 0.05)
n_lfc <- sum(!is.na(res_limma$padj) & res_limma$padj < 0.05 &
               abs(res_limma$log2FoldChange) > 1)

cat("\n--- BRCA limma/voom + UQ ---\n")
cat("DEGs (padj<0.05):           ", n_p,   "\n")
cat("DEGs (padj<0.05, |lfc|>1):  ", n_lfc, "\n")

cat("\nSaved: results/brca_limma_UQ_centralized_results.csv\n")
