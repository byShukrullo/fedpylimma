suppressMessages({library(limma); library(edgeR); library(metafor)})
f <- commandArgs(TRUE)[1]
y <- as.matrix(read.csv(paste0(f, "_counts.csv")))
m <- read.csv(paste0(f, "_meta.csv")); m$site <- factor(m$site)
out <- list()
d <- calcNormFactors(DGEList(y), method = "upperquartile")
for (k in c("group", "group_site")) {
  X <- if (k == "group") model.matrix(~ group, m) else model.matrix(~ group + site, m)
  e <- eBayes(lmFit(voom(d, X, span = 0.5, adaptive.span = FALSE), X))
  out[[paste0(k, "_b")]] <- e$coefficients[, "group"]
  out[[paste0(k, "_p")]] <- e$p.value[, "group"]
}
s <- as.matrix(read.csv(paste0(f, "_sites.csv"))); K <- ncol(s) / 2
for (k in c("meta_fixed", "meta_random")) {
  b <- p <- rep(NA_real_, nrow(y))
  for (g in 1:300) {
    est <- s[g, 1:K]; se <- s[g, K + 1:K]; ok <- is.finite(est) & is.finite(se)
    if (!any(ok)) next
    r <- rma(est[ok], sei = se[ok], method = if (k == "meta_fixed") "FE" else "DL")
    b[g] <- r$beta; p[g] <- r$pval
  }
  out[[paste0(k, "_b")]] <- b; out[[paste0(k, "_p")]] <- p
}
write.csv(as.data.frame(out), paste0(f, "_r.csv"), row.names = FALSE)
