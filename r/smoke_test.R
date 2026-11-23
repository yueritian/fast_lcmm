# Smoke checks for the sourceable FastLCMM R interface.
#
# This script intentionally stays lightweight. It always checks that
# r/fastlcmm.R can be sourced. If reticulate is installed and fast_lcmm can be
# imported from the selected Python environment, it also runs a tiny end-to-end
# fit on generated data.

args <- commandArgs(trailingOnly = FALSE)
file_arg <- "--file="
script_path <- normalizePath(sub(file_arg, "", args[startsWith(args, file_arg)]), mustWork = FALSE)
repo_root <- normalizePath(file.path(dirname(script_path), ".."), mustWork = FALSE)
wrapper <- file.path(repo_root, "r", "fastlcmm.R")

source(wrapper)
cat("[fastlcmm-r-smoke] source check: ok\n")

if (!requireNamespace("reticulate", quietly = TRUE)) {
  cat("[fastlcmm-r-smoke] reticulate is not installed; end-to-end check skipped\n")
  quit(status = 0)
}

python <- Sys.getenv("FASTLCMM_PYTHON", unset = NA_character_)
if (!is.na(python) && nzchar(python)) {
  reticulate::use_python(python, required = TRUE)
}

available <- fastlcmm_available()
cat("[fastlcmm-r-smoke] python import available:", available, "\n")
if (!available) {
  cat("[fastlcmm-r-smoke] end-to-end check skipped because fast_lcmm is not importable\n")
  quit(status = 0)
}

cat("[fastlcmm-r-smoke] fast_lcmm version:", fastlcmm_version(), "\n")

df <- fastlcmm_simulate_lcmm(n_subjects = 30, n_timepoints = 8, seed = 20260613)
fit <- fastlcmm_hlme(
  df,
  fixed = "Y ~ Time + I(Time^2)",
  subject = "ID",
  ng = 2,
  random = "~ 1",
  mixture = "~ Time + I(Time^2)",
  rep = 2,
  maxiter = 3,
  device = "cpu",
  verbose = FALSE
)

cat("[fastlcmm-r-smoke] BIC:", fastlcmm_bic(fit), "\n")
pp <- fastlcmm_postprob(fit)
cat("[fastlcmm-r-smoke] posterior rows:", nrow(pp), "\n")

df$Y2 <- 0.7 * df$Y
multi_fit <- fastlcmm_multlcmm(
  df,
  fixed = "Y + Y2 ~ Time",
  subject = "ID",
  ng = 2,
  random = "~ 1",
  link = c("linear", "linear"),
  rep = 1,
  maxiter = 2,
  gh_nodes = 3,
  device = "cpu",
  dtype = "float64",
  seed = 20260711,
  verbose = FALSE
)
cat("[fastlcmm-r-smoke] multlcmm dtype:",
    reticulate::py_to_r(multi_fit$optimization_notes[["dtype"]]), "\n")
cat("[fastlcmm-r-smoke] multlcmm seed:",
    reticulate::py_to_r(multi_fit$optimization_notes[["seed"]]), "\n")
cat("[fastlcmm-r-smoke] end-to-end check: ok\n")
