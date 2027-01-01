# True NARFCS (Tompsett, Leacy, Moreno-Betancur, Heron & White 2018) via mice's
# mnar.norm imputation method -- the published implementation, not our delta-adjusted MICE.
#
# Called by run_true_narfcs.py once per (case, replicate):
#   Rscript narfcs_mice.R <in.csv> <out.csv> <M> <seed> <c1,c2,...>
# in.csv : the predictor columns, then `y` (NA on the masked rows), then `dlt` (the
#          per-row sensitivity parameter delta, constant within a subgroup).
# For each grid factor c, y is imputed with method "mnar.norm" and
#   ums = "0+1*dlt", umx = c * dlt
# i.e. imputed y = Bayesian normal-regression draw (proper: beta and sigma drawn) +
# c * delta_g on the missing rows. One incomplete variable with complete predictors, so a
# single FCS cycle (maxit = 1) is the full procedure.
# out.csv: one row per masked row, columns c<c>_m<m>.

args <- commandArgs(trailingOnly = TRUE)
in_csv <- args[1]; out_csv <- args[2]
M <- as.integer(args[3]); seed <- as.integer(args[4])
grid <- as.numeric(strsplit(args[5], ",")[[1]])

suppressPackageStartupMessages(library(mice))
d <- read.csv(in_csv)
dlt <- d$dlt
dat <- d[, setdiff(names(d), "dlt"), drop = FALSE]
miss <- is.na(dat$y)

meth <- make.method(dat)
meth[] <- ""
meth["y"] <- "mnar.norm"
pred <- make.predictorMatrix(dat)
pred[,] <- 0
pred["y", setdiff(names(dat), "y")] <- 1

out <- list()
for (cf in grid) {
  umx <- matrix(cf * dlt, ncol = 1, dimnames = list(NULL, "dlt"))
  imp <- mice(dat, m = M, method = meth, predictorMatrix = pred, maxit = 1,
              blots = list(y = list(ums = "0+1*dlt", umx = umx)),
              seed = seed, printFlag = FALSE)
  for (m in seq_len(M)) {
    out[[sprintf("c%s_m%d", format(cf), m)]] <- imp$imp$y[[m]]
  }
}
write.csv(as.data.frame(out), out_csv, row.names = FALSE)
