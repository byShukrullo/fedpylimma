# ============================================================
# 02_centralized_dea_UQ.R
# Centralized DEA on Bottomly dataset using UPPER-QUARTILE
# normalization to match the federated FedLimma implementation.
#
# Why UQ? TMM (used in original 02_centralized_dea.R) cannot be
# computed in a federated setting because it requires choosing
# one sample as a reference and broadcasting its counts to all
# parties. UQ is computed per-sample (75th percentile) and is
# trivially federatable. This is also why Flimma (2021) uses UQ.
#
# This produces the FAIR baseline for comparing against the
# Flower-based federated implementation.
# ============================================================

suppressPackageStartupMessages({
  library(DESeq2)
  library(limma)
  library(edgeR)
})

cat("Loading data...\n")

counts <- read.table("data/bottomly_counts_filtered.txt",
                     header = TRUE, row.names = 1, sep = "\t")

meta <- read.table("data/bottomly_metadata.txt",
                   header = TRUE, row.names = 1, sep = "\t")

meta_ordered        <- meta[colnames(counts), , drop = FALSE]
meta_ordered$strain <- factor(meta_ordered$strain, levels = c("B6", "D2"))

cat("Samples:", nrow(meta_ordered),
    "| B6:", sum(meta_ordered$strain == "B6"),
    "| D2:", sum(meta_ordered$strain == "D2"), "\n")
cat("Genes (input):", nrow(counts), "\n")

# ============================================================
# limma/voom with UPPER-QUARTILE normalization
# ============================================================
cat("\n--- Running limma/voom with UQ normalization ---\n")

group      <- factor(meta_ordered$strain, levels = c("B6", "D2"))

# IMPORTANT: use ~ group instead of ~ 0 + group so the design matrix
# matches what FedLimma uses (intercept + group), making coefficients
# directly comparable.
design_mat <- model.matrix(~ group)
# columns are: (Intercept), groupD2

dge <- DGEList(counts = counts, group = group)

# *** KEY CHANGE: upper-quartile instead of TMM ***
dge <- calcNormFactors(dge, method = "upperquartile")

# (No filterByExpr: the input file is already pre-filtered, and
# the FedLimma run also disables the filter to match.)
v   <- voom(dge, design_mat, plot = FALSE)

fit  <- lmFit(v, design_mat)
fit  <- eBayes(fit)

# coef = "groupD2" gives D2 vs B6 (B6 is reference)
res_limma <- topTable(fit, coef = "groupD2", number = Inf, sort.by = "none")
res_limma$gene_id <- rownames(res_limma)

# Rename to match the existing CSV convention used in this project
names(res_limma)[names(res_limma) == "logFC"]     <- "log2FoldChange"
names(res_limma)[names(res_limma) == "P.Value"]   <- "pvalue"
names(res_limma)[names(res_limma) == "adj.P.Val"] <- "padj"

write.csv(res_limma,
          "results/limma_UQ_centralized_results.csv",
          row.names = FALSE)

n_limma <- sum(!is.na(res_limma$padj) &
                 res_limma$padj < 0.05 &
                 abs(res_limma$log2FoldChange) > 1)
n_limma_p <- sum(!is.na(res_limma$padj) & res_limma$padj < 0.05)

cat("limma/voom + UQ DEGs (padj<0.05, |lfc|>1):", n_limma, "\n")
cat("limma/voom + UQ DEGs (padj<0.05 only):    ", n_limma_p, "\n")

cat("\nSaved: results/limma_UQ_centralized_results.csv\n")
cat("Use this as the baseline for FedLimma comparisons.\n")
