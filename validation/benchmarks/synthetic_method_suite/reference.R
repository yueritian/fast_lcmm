suppressPackageStartupMessages({
  library(lcmm)
})

args <- commandArgs(trailingOnly = TRUE)
input <- args[[1]]
out_dir <- args[[2]]
grid_rep <- ifelse(length(args) >= 3, as.integer(args[[3]]), 50L)
grid_maxiter <- ifelse(length(args) >= 4, as.integer(args[[4]]), 10L)
methods_arg <- ifelse(length(args) >= 5, args[[5]], "all")
r_workers <- ifelse(length(args) >= 6, as.integer(args[[6]]), 1L)
target_ng <- ifelse(length(args) >= 7, as.integer(args[[7]]), 2L)
minit_maxiter <- ifelse(length(args) >= 8, as.integer(args[[8]]), max(50L, grid_maxiter))

dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)
df <- read.csv(input)
df$ID <- as.integer(df$ID)
df$Y01 <- pmin(pmax((df$Y - min(df$Y, na.rm = TRUE)) / (max(df$Y, na.rm = TRUE) - min(df$Y, na.rm = TRUE)), 1e-4), 1 - 1e-4)
df$Yord <- as.integer(cut(df$Y, breaks = quantile(df$Y, probs = seq(0, 1, length.out = 5), na.rm = TRUE), include.lowest = TRUE, labels = FALSE))
fit_df <- df[, setdiff(names(df), c("generated_class", "true_class")), drop = FALSE]

all_methods <- c(
  "hlme_random_intercept",
  "hlme_random_slope",
  "hlme_classmb",
  "lcmm_linear",
  "lcmm_beta",
  "lcmm_splines",
  "lcmm_thresholds"
)
methods <- if (methods_arg == "all") all_methods else strsplit(methods_arg, ",", fixed = TRUE)[[1]]
methods <- intersect(methods, all_methods)

cl <- NULL
if (!is.na(r_workers) && r_workers > 1L) {
  cl <- parallel::makeCluster(r_workers)
  parallel::clusterExport(cl, c("target_ng"), envir = environment())
  on.exit(parallel::stopCluster(cl), add = TRUE)
}

fit_case <- function(method) {
  set.seed(20260719)
  t0 <- proc.time()[["elapsed"]]
  if (method == "hlme_random_intercept") {
    m1 <- hlme(Y ~ Time + I(Time^2), random = ~ 1, subject = "ID", ng = 1, data = fit_df, maxiter = minit_maxiter)
    fit <- if (target_ng == 1L) m1 else gridsearch(hlme(Y ~ Time + I(Time^2), mixture = ~ Time + I(Time^2), random = ~ 1, subject = "ID", ng = target_ng, nwg = TRUE, data = fit_df, B = random(m1), maxiter = grid_maxiter), rep = grid_rep, maxiter = grid_maxiter, minit = m1, cl = cl)
  } else if (method == "hlme_random_slope") {
    m1 <- hlme(Y ~ Time + I(Time^2), random = ~ Time, subject = "ID", ng = 1, idiag = TRUE, data = fit_df, maxiter = minit_maxiter)
    fit <- if (target_ng == 1L) m1 else gridsearch(hlme(Y ~ Time + I(Time^2), mixture = ~ Time + I(Time^2), random = ~ Time, subject = "ID", ng = target_ng, idiag = TRUE, nwg = TRUE, data = fit_df, B = random(m1), maxiter = grid_maxiter), rep = grid_rep, maxiter = grid_maxiter, minit = m1, cl = cl)
  } else if (method == "hlme_classmb") {
    m1 <- hlme(Y ~ Time + I(Time^2), random = ~ 1, subject = "ID", ng = 1, data = fit_df, maxiter = minit_maxiter)
    fit <- if (target_ng == 1L) m1 else gridsearch(hlme(Y ~ Time + I(Time^2), mixture = ~ Time + I(Time^2), classmb = ~ X1 + X2, random = ~ 1, subject = "ID", ng = target_ng, nwg = TRUE, data = fit_df, B = random(m1), maxiter = grid_maxiter), rep = grid_rep, maxiter = grid_maxiter, minit = m1, cl = cl)
  } else if (method == "lcmm_linear") {
    m1 <- lcmm(Y ~ Time + I(Time^2), random = ~ 1, subject = "ID", ng = 1, link = "linear", data = fit_df, maxiter = minit_maxiter)
    fit <- if (target_ng == 1L) m1 else gridsearch(lcmm(Y ~ Time + I(Time^2), mixture = ~ Time + I(Time^2), random = ~ 1, subject = "ID", ng = target_ng, link = "linear", data = fit_df, B = random(m1), maxiter = grid_maxiter), rep = grid_rep, maxiter = grid_maxiter, minit = m1, cl = cl)
  } else if (method == "lcmm_beta") {
    m1 <- lcmm(Y01 ~ Time + I(Time^2), random = ~ 1, subject = "ID", ng = 1, link = "beta", data = fit_df, maxiter = minit_maxiter)
    fit <- if (target_ng == 1L) m1 else gridsearch(lcmm(Y01 ~ Time + I(Time^2), mixture = ~ Time + I(Time^2), random = ~ 1, subject = "ID", ng = target_ng, link = "beta", data = fit_df, B = random(m1), maxiter = grid_maxiter), rep = grid_rep, maxiter = grid_maxiter, minit = m1, cl = cl)
  } else if (method == "lcmm_splines") {
    m1 <- lcmm(Y ~ Time + I(Time^2), random = ~ 1, subject = "ID", ng = 1, link = "5-quant-splines", data = fit_df, maxiter = minit_maxiter)
    fit <- if (target_ng == 1L) m1 else gridsearch(lcmm(Y ~ Time + I(Time^2), mixture = ~ Time + I(Time^2), random = ~ 1, subject = "ID", ng = target_ng, link = "5-quant-splines", data = fit_df, B = random(m1), maxiter = grid_maxiter), rep = grid_rep, maxiter = grid_maxiter, minit = m1, cl = cl)
  } else if (method == "lcmm_thresholds") {
    m1 <- lcmm(Yord ~ Time + I(Time^2), random = ~ 1, subject = "ID", ng = 1, link = "thresholds", data = fit_df, maxiter = minit_maxiter)
    fit <- if (target_ng == 1L) m1 else gridsearch(lcmm(Yord ~ Time + I(Time^2), mixture = ~ Time + I(Time^2), random = ~ 1, subject = "ID", ng = target_ng, link = "thresholds", data = fit_df, B = random(m1), maxiter = grid_maxiter), rep = grid_rep, maxiter = grid_maxiter, minit = m1, cl = cl)
  } else {
    stop(paste("unknown method", method))
  }
  elapsed <- proc.time()[["elapsed"]] - t0
  pp <- fit$pprob
  write.csv(pp, file.path(out_dir, paste0(method, "_r_postprob.csv")), row.names = FALSE)
  estimates <- as.numeric(fit$best)
  parameter_names <- names(fit$best)
  if (is.null(parameter_names) || length(parameter_names) != length(estimates)) {
    parameter_names <- paste0("param_", seq_along(estimates))
  }
  write.csv(data.frame(parameter = parameter_names, estimate = estimates), file.path(out_dir, paste0(method, "_r_parameters.csv")), row.names = FALSE)
  npm <- fit$npm
  if (is.null(npm) || length(npm) == 0) {
    npm <- length(fit$best)
  }
  data.frame(method = method, ng = fit$ng, loglik = fit$loglik, BIC = fit$BIC, conv = fit$conv, npm = npm, time_sec = elapsed)
}

rows <- lapply(methods, fit_case)
summary <- do.call(rbind, rows)
write.csv(summary, file.path(out_dir, "r_summary.csv"), row.names = FALSE)
write.csv(df, file.path(out_dir, "input.csv"), row.names = FALSE)
