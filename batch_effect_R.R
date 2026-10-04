# R limma-voom, ~ group + site dizayn bilan.
# batch_effect_experiment.py dan KEYIN yurgiziladi (u counts_batched.txt ni yozadi).
suppressPackageStartupMessages({library(limma); library(edgeR)})

args   <- commandArgs(trailingOnly = TRUE)
outdir <- if (length(args) >= 1) args[1] else "batch_effect_out"

counts <- read.table(file.path(outdir, "counts_batched.txt"),
                     header = TRUE, row.names = 1, sep = "\t", check.names = FALSE)
sa <- read.csv(file.path(outdir, "site_assignment.csv"), stringsAsFactors = FALSE)

stopifnot(all(sa$sample %in% colnames(counts)))
counts <- counts[, sa$sample, drop = FALSE]

grp  <- factor(sa$group)
grp  <- relevel(grp, ref = levels(grp)[1])
site <- factor(sa$site)

design <- model.matrix(~ grp + site)
cat("design columns:", colnames(design), "\n")

dge <- calcNormFactors(DGEList(counts = counts, group = grp), method = "upperquartile")
fit <- eBayes(lmFit(voom(dge, design, plot = FALSE), design))

res <- topTable(fit, coef = 2, number = Inf, sort.by = "none")
res$gene_id <- rownames(res)
names(res)[names(res) == "logFC"]     <- "log2FoldChange"
names(res)[names(res) == "P.Value"]   <- "pvalue"
names(res)[names(res) == "adj.P.Val"] <- "padj"

out <- file.path(outdir, "adjusted_R_limma.csv")
write.csv(res, out, row.names = FALSE)
cat("genes:", nrow(res), "| DEGs(padj<0.05):", sum(res$padj < 0.05, na.rm = TRUE), "\n")
cat("saqlandi:", out, "\n")
