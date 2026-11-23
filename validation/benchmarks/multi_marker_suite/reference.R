suppressPackageStartupMessages({ library(lcmm) })

args <- commandArgs(trailingOnly = TRUE)
input <- if (length(args) >= 1) args[[1]] else "validation/data/generated/multi_marker/multi_marker_n500_t24.csv"
out <- if (length(args) >= 2) args[[2]] else "validation/reports/benchmarks/multi_marker_suite/n500"
grid_rep <- if (length(args) >= 3) as.integer(args[[3]]) else 50L
grid_maxiter <- if (length(args) >= 4) as.integer(args[[4]]) else 10L
methods_arg <- if (length(args) >= 5) args[[5]] else ""
r_workers <- if (length(args) >= 6) as.integer(args[[6]]) else 1L
target_ng <- if (length(args) >= 7) as.integer(args[[7]]) else 2L
thresholds_nMC <- if (length(args) >= 8) as.integer(args[[8]]) else 100L
r_workers <- max(1L, r_workers)
target_ng <- max(1L, target_ng)
thresholds_nMC <- max(20L, thresholds_nMC)
r_parallel_backend <- if (r_workers > 1L) "parallel::makeCluster" else "none"
r_cluster <- NULL
if (r_workers > 1L) {
  r_cluster <- parallel::makeCluster(r_workers)
  parallel::clusterExport(r_cluster, c("target_ng", "thresholds_nMC"), envir = environment())
  on.exit(parallel::stopCluster(r_cluster), add = TRUE)
}

dir.create(out, recursive = TRUE, showWarnings = FALSE)
df <- read.csv(input, stringsAsFactors = FALSE)
df <- df[order(df$ID, df$Time), ]
if ("Y_ord" %in% names(df)) df$Y_ord_r <- as.integer(df$Y_ord) + 1L
fit_df <- df[, setdiff(names(df), c("generated_class", "true_class")), drop = FALSE]

fit_one <- function(method) {
  set.seed(20260613)
  t0 <- proc.time()[["elapsed"]]
  minit_status <- "not_started"; minit_conv <- NA_integer_; minit_runtime_sec <- NA_real_; minit_error <- NA_character_
  minit_loglik <- NA_real_; minit_BIC <- NA_real_; minit_AIC <- NA_real_; minit_npm <- NA_integer_
  fit_minit <- function(expr) {
    t_minit <- proc.time()[["elapsed"]]
    fit <- tryCatch(expr, error = function(e) e)
    minit_runtime_sec <<- proc.time()[["elapsed"]] - t_minit
    if (inherits(fit, "error")) {
      minit_status <<- "FAIL"; minit_error <<- conditionMessage(fit); return(fit)
    }
    minit_conv <<- fit$conv
    minit_loglik <<- fit$loglik
    minit_BIC <<- fit$BIC
    minit_AIC <<- fit$AIC
    minit_npm <<- length(fit$best)
    if (!isTRUE(fit$conv == 1)) {
      minit_status <<- "FAIL"; minit_error <<- paste0("ng=1 minit did not converge; conv=", fit$conv)
    } else {
      minit_status <<- "PASS"
    }
    fit
  }
  result <- tryCatch({
    if (method == "mult_linear_linear") {
      m1 <- fit_minit(multlcmm(Y_cont1 + Y_cont2 ~ Time + I(Time^2), random = ~ 1, subject = "ID", ng = 1, link = c("linear", "linear"), data = fit_df, verbose = FALSE))
      if (target_ng == 1L) m2 <- m1 else m2 <- gridsearch(multlcmm(Y_cont1 + Y_cont2 ~ Time + I(Time^2), mixture = ~ Time + I(Time^2), random = ~ 1, subject = "ID", ng = target_ng, link = c("linear", "linear"), data = fit_df, B = random(m1), verbose = FALSE), rep = grid_rep, maxiter = grid_maxiter, minit = m1, cl = r_cluster)
    } else if (method == "mult_linear_beta") {
      m1 <- fit_minit(multlcmm(Y_cont1 + Y_beta ~ Time + I(Time^2), random = ~ 1, subject = "ID", ng = 1, link = c("linear", "beta"), data = fit_df, verbose = FALSE, convB = 1e-2, convL = 1e-2, convG = 1e-2))
      if (target_ng == 1L) m2 <- m1 else m2 <- gridsearch(multlcmm(Y_cont1 + Y_beta ~ Time + I(Time^2), mixture = ~ Time + I(Time^2), random = ~ 1, subject = "ID", ng = target_ng, link = c("linear", "beta"), data = fit_df, B = random(m1), verbose = FALSE), rep = grid_rep, maxiter = grid_maxiter, minit = m1, cl = r_cluster)
    } else if (method == "mult_linear_splines") {
      m1 <- fit_minit(multlcmm(Y_cont1 + Y_spline ~ Time + I(Time^2), random = ~ 1, subject = "ID", ng = 1, link = c("linear", "5-quant-splines"), data = fit_df, verbose = FALSE))
      if (target_ng == 1L) m2 <- m1 else m2 <- gridsearch(multlcmm(Y_cont1 + Y_spline ~ Time + I(Time^2), mixture = ~ Time + I(Time^2), random = ~ 1, subject = "ID", ng = target_ng, link = c("linear", "5-quant-splines"), data = fit_df, B = random(m1), verbose = FALSE), rep = grid_rep, maxiter = grid_maxiter, minit = m1, cl = r_cluster)
    } else if (method == "mult_linear_thresholds") {
      pilot_ids <- unique(fit_df$ID)[seq_len(min(120L, length(unique(fit_df$ID))))]
      pilot <- fit_df[fit_df$ID %in% pilot_ids, , drop = FALSE]
      pilot_linear <- multlcmm(Y_cont1 + Y_ord_r ~ Time + I(Time^2), random = ~ 1, subject = "ID", ng = 1, link = c("linear", "linear"), data = pilot, verbose = FALSE, maxiter = grid_maxiter)
      b0 <- as.numeric(pilot_linear$best)
      b0 <- c(b0[1:6], -1.5, 1.2, 1.2)
      pilot_threshold <- multlcmm(Y_cont1 + Y_ord_r ~ Time + I(Time^2), random = ~ 1, subject = "ID", ng = 1, link = c("linear", "thresholds"), data = pilot, B = b0, verbose = FALSE, maxiter = grid_maxiter, nMC = thresholds_nMC)
      m1 <- fit_minit(multlcmm(Y_cont1 + Y_ord_r ~ Time + I(Time^2), random = ~ 1, subject = "ID", ng = 1, link = c("linear", "thresholds"), data = fit_df, B = as.numeric(pilot_threshold$best), verbose = FALSE, maxiter = grid_maxiter, nMC = thresholds_nMC))
      if (target_ng == 1L) {
        m2 <- m1
      } else if (grid_rep <= 1L) {
        m2 <- multlcmm(Y_cont1 + Y_ord_r ~ Time + I(Time^2), mixture = ~ Time + I(Time^2), random = ~ 1, subject = "ID", ng = target_ng, link = c("linear", "thresholds"), data = fit_df, B = m1, verbose = FALSE, maxiter = grid_maxiter, nMC = thresholds_nMC)
      } else {
        m2 <- gridsearch(multlcmm(Y_cont1 + Y_ord_r ~ Time + I(Time^2), mixture = ~ Time + I(Time^2), random = ~ 1, subject = "ID", ng = target_ng, link = c("linear", "thresholds"), data = fit_df, B = random(m1), verbose = FALSE, nMC = thresholds_nMC), rep = grid_rep, maxiter = grid_maxiter, minit = m1, cl = r_cluster)
      }
    } else {
      stop("Unknown method: ", method)
    }
    list(model = m2, error = NA_character_)
  }, error = function(e) list(model = NULL, error = conditionMessage(e)))
  runtime_sec <- proc.time()[["elapsed"]] - t0
  if (is.null(result$model)) {
    if (!is.na(minit_error) && !nzchar(result$error)) result$error <- minit_error
    return(data.frame(method = method, ng = target_ng, status = "FAIL", loglik = NA, BIC = NA, AIC = NA, npm = NA, conv = NA, runtime_sec = runtime_sec, r_workers = r_workers, r_parallel_backend = r_parallel_backend, minit_status = minit_status, minit_conv = minit_conv, minit_loglik = minit_loglik, minit_BIC = minit_BIC, minit_AIC = minit_AIC, minit_npm = minit_npm, minit_runtime_sec = minit_runtime_sec, error = result$error))
  }
  m <- result$model
    write.csv(m$pprob, file.path(out, paste0(method, "_r_postprob.csv")), row.names = FALSE)
    estimates <- as.numeric(m$best)
    parameter_names <- names(m$best)
    if (is.null(parameter_names) || length(parameter_names) != length(estimates)) {
      parameter_names <- paste0("param_", seq_along(estimates))
    }
    write.csv(data.frame(parameter = parameter_names, estimate = estimates), file.path(out, paste0(method, "_r_parameters.csv")), row.names = FALSE)
  data.frame(method = method, ng = target_ng, status = "PASS", loglik = m$loglik, BIC = m$BIC, AIC = m$AIC, npm = length(m$best), conv = m$conv, runtime_sec = runtime_sec, r_workers = r_workers, r_parallel_backend = r_parallel_backend, minit_status = minit_status, minit_conv = minit_conv, minit_loglik = minit_loglik, minit_BIC = minit_BIC, minit_AIC = minit_AIC, minit_npm = minit_npm, minit_runtime_sec = minit_runtime_sec, error = NA_character_)
}

methods <- c("mult_linear_linear", "mult_linear_beta", "mult_linear_splines", "mult_linear_thresholds")
if (nzchar(methods_arg)) {
  requested <- trimws(strsplit(methods_arg, ",", fixed = TRUE)[[1]])
  unknown <- setdiff(requested, methods)
  if (length(unknown) > 0) stop("Unknown method(s): ", paste(unknown, collapse = ", "))
  methods <- requested
}

summary_path <- file.path(out, "r_summary.csv")
for (method in methods) {
  row <- fit_one(method)
  if (file.exists(summary_path)) {
    existing <- read.csv(summary_path, stringsAsFactors = FALSE)
    existing <- existing[existing$method != method, , drop = FALSE]
    all_cols <- union(names(existing), names(row))
    for (col in setdiff(all_cols, names(existing))) existing[[col]] <- NA
    for (col in setdiff(all_cols, names(row))) row[[col]] <- NA
    summary <- rbind(existing[, all_cols, drop = FALSE], row[, all_cols, drop = FALSE])
  } else {
    summary <- row
  }
  write.csv(summary, summary_path, row.names = FALSE)
  cat(sprintf("[R] %s %s runtime_sec=%.2f\n", method, row$status[[1]], as.numeric(row$runtime_sec[[1]])))
  flush.console()
}
write.csv(df, file.path(out, "input.csv"), row.names = FALSE)
