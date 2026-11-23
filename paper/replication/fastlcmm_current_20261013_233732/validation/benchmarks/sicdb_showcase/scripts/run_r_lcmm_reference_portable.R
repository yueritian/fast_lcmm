# Portability edits only: explicit input, output and log directories. Model/search expressions unchanged.
suppressPackageStartupMessages(library(lcmm))

args <- commandArgs(trailingOnly = TRUE)
get_arg <- function(name, default = NULL) {
  key <- paste0("--", name)
  idx <- match(key, args)
  if (is.na(idx)) return(default)
  args[[idx + 1]]
}
subset_n <- get_arg("subset", "50")
k_values <- as.integer(strsplit(get_arg("k-values", "2"), ",")[[1]])
rep_n <- as.integer(get_arg("rep", "5"))
maxiter_n <- as.integer(get_arg("maxiter", "10"))
minit_maxiter_n <- as.integer(get_arg("minit-maxiter", "80"))
workers <- as.integer(get_arg("workers", "1"))
outcome_set <- get_arg("outcome-set", "core4")
time_spec <- get_arg("time-spec", "quadratic")
run_label <- get_arg("run-label", "")
seed_arg <- get_arg("seed", "")
seed_value <- if (nzchar(seed_arg)) as.integer(seed_arg) else NA_integer_
file_prefix <- if (nzchar(run_label)) paste0("r_", run_label) else "r"
if (!is.na(seed_value)) {
  set.seed(seed_value)
}

root <- normalizePath(getwd(), winslash = "/")
input_csv <- get_arg("input", file.path(root, "input", paste0("reference_subset_n", subset_n, ".csv")))
output_suffix <- if (outcome_set == "core4" && time_spec == "quadratic") {
  paste0("reference_n", subset_n)
} else {
  paste0("reference_n", subset_n, "_", outcome_set, "_", time_spec)
}
output_root <- get_arg("out", file.path(root, "outputs", output_suffix))
log_dir <- get_arg("log-dir", file.path(root, "logs"))
dir.create(output_root, recursive = TRUE, showWarnings = FALSE)
dir.create(log_dir, recursive = TRUE, showWarnings = FALSE)
log_label <- if (nzchar(run_label)) paste0("_", run_label) else ""
log_path <- file.path(log_dir, paste0("reference_r", log_label, "_n", subset_n, "_", format(Sys.time(), "%Y%m%d_%H%M%S"), ".log"))

log_line <- function(msg) {
  line <- paste0("[", format(Sys.time(), "%Y-%m-%dT%H:%M:%S"), "] ", msg)
  cat(line, "\n")
  cat(line, "\n", file = log_path, append = TRUE)
}

write_named_vector <- function(x, path, value_name = "value") {
  names_x <- names(x)
  if (is.null(names_x)) names_x <- rep("", length(x))
  out <- data.frame(index = seq_along(x), name = names_x, value = as.numeric(x))
  names(out)[3] <- value_name
  write.csv(out, path, row.names = FALSE)
}

write_lcmm_diagnostics <- function(fit, dir_path, prefix) {
  write_named_vector(fit$best, file.path(dir_path, paste0(prefix, "_best_parameters.csv")))
  write_named_vector(fit$V, file.path(dir_path, paste0(prefix, "_V_packed.csv")))
  if (!is.null(fit$cholesky)) {
    write_named_vector(fit$cholesky, file.path(dir_path, paste0(prefix, "_cholesky.csv")))
  }
  if (!is.null(fit$wRandom)) {
    write_named_vector(fit$wRandom, file.path(dir_path, paste0(prefix, "_wRandom.csv")))
  }
  if (!is.null(fit$b0Random)) {
    write_named_vector(fit$b0Random, file.path(dir_path, paste0(prefix, "_b0Random.csv")))
  }
}

if (!file.exists(input_csv)) stop(paste("Missing input CSV:", input_csv))
df <- read.csv(input_csv)
df$ID_original <- df$ID
df$Time01 <- df$Time / 72.0
for (col in c("log_lactate", "log_creatinine", "neg_platelets", "neg_pf_ratio")) {
  sd_col <- sd(df[[col]], na.rm = TRUE)
  if (!is.na(sd_col) && sd_col > 0) {
    df[[col]] <- (df[[col]] - mean(df[[col]], na.rm = TRUE)) / sd_col
  }
}
df$ID <- as.integer(as.factor(df$ID))

outcome_sets <- list(
  core2 = c("log_lactate", "log_creatinine"),
  core3 = c("log_lactate", "log_creatinine", "neg_platelets"),
  core3_platelets = c("log_lactate", "log_creatinine", "neg_platelets"),
  core3_pf = c("log_lactate", "log_creatinine", "neg_pf_ratio"),
  core4 = c("log_lactate", "log_creatinine", "neg_platelets", "neg_pf_ratio")
)
time_specs <- list(
  linear = "~ Time01",
  quadratic = "~ Time01 + I(Time01^2)"
)
if (!outcome_set %in% names(outcome_sets)) stop(paste("Unknown outcome-set:", outcome_set))
if (!time_spec %in% names(time_specs)) stop(paste("Unknown time-spec:", time_spec))
outcomes <- outcome_sets[[outcome_set]]
rhs <- sub("^~ ", "", time_specs[[time_spec]])
fixed_formula <- as.formula(paste(paste(outcomes, collapse = " + "), "~", rhs))
mixture_formula <- as.formula(time_specs[[time_spec]])
links <- rep("linear", length(outcomes))

if (workers > 1) {
  cl <- parallel::makeCluster(workers)
} else {
  cl <- NULL
}
on.exit({ if (!is.null(cl)) parallel::stopCluster(cl) }, add = TRUE)

fit_minit <- function(data, maxiter_n) {
  multlcmm(
    fixed = fixed_formula,
    random = ~ 1,
    subject = "ID",
    ng = 1,
    link = links,
    data = data,
    verbose = FALSE,
    convB = 1e-2,
    convL = 1e-2,
    convG = 1e-2,
    maxiter = maxiter_n
  )
}

log_line(paste0("R lcmm minit start n=", subset_n, " rows=", nrow(df), " subjects=", length(unique(df$ID)), " outcome_set=", outcome_set, " time_spec=", time_spec, " minit_maxiter=", minit_maxiter_n, " seed=", ifelse(is.na(seed_value), "NA", seed_value), " run_label=", ifelse(nzchar(run_label), run_label, "default")))
m1 <- fit_minit(df, minit_maxiter_n)
log_line(paste0("R lcmm minit finish: BIC=", round(m1$BIC, 3), " conv=", m1$conv, " gconv=", paste(signif(m1$gconv, 4), collapse = "/")))
minit_row <- data.frame(
  engine = "R_lcmm",
  subset = as.integer(subset_n),
  outcome_set = outcome_set,
  time_spec = time_spec,
  run_label = ifelse(nzchar(run_label), run_label, "default"),
  seed = ifelse(is.na(seed_value), NA_integer_, seed_value),
  K = 1,
  rows = nrow(df),
  subjects = length(unique(df$ID)),
  rep = 1,
  maxiter = minit_maxiter_n,
  elapsed_sec = NA_real_,
  loglik = m1$loglik,
  AIC = m1$AIC,
  BIC = m1$BIC,
  conv = m1$conv,
  niter = m1$niter
)
write.csv(minit_row, file.path(output_root, paste0(file_prefix, "_minit_summary.csv")), row.names = FALSE)
write_lcmm_diagnostics(m1, output_root, paste0(file_prefix, "_minit"))
all_rows <- list()
for (k in k_values) {
  model_dir <- file.path(output_root, paste0("K", k))
  dir.create(model_dir, recursive = TRUE, showWarnings = FALSE)
  log_line(paste0("R lcmm start n=", subset_n, " K=", k, " rep=", rep_n, " maxiter=", maxiter_n, " rows=", nrow(df), " subjects=", length(unique(df$ID))))
  t0 <- proc.time()[["elapsed"]]
  fit <- if (k == 1L) {
    m1
  } else {
      gridsearch(
        multlcmm(
        fixed = fixed_formula,
        mixture = mixture_formula,
        random = ~ 1,
        subject = "ID",
        ng = k,
        link = links,
        data = df,
        B = random(m1),
        verbose = FALSE,
        convB = 1e-2,
        convL = 1e-2,
        convG = 1e-2
      ),
      rep = rep_n,
      maxiter = maxiter_n,
      minit = m1,
      cl = cl
    )
  }
  elapsed <- proc.time()[["elapsed"]] - t0
  class_col <- if ("class" %in% names(fit$pprob)) "class" else names(fit$pprob)[ncol(fit$pprob)]
  id_map <- unique(df[, c("ID", "ID_original")])
  pprob_full <- merge(fit$pprob, id_map, by = "ID", all.x = TRUE)
  pprob_full$ID <- pprob_full$ID_original
  pprob_full$ID_original <- NULL
  write.csv(pprob_full, file.path(model_dir, paste0(file_prefix, "_pprob_full.csv")), row.names = FALSE)
  classes <- merge(data.frame(ID = fit$pprob$ID, r_class = fit$pprob[[class_col]]), id_map, by = "ID", all.x = TRUE)
  classes_out <- data.frame(ID = classes$ID_original, r_class = classes$r_class)
  write.csv(classes_out, file.path(model_dir, paste0(file_prefix, "_classes.csv")), row.names = FALSE)
  row <- data.frame(
    engine = "R_lcmm",
    subset = as.integer(subset_n),
    outcome_set = outcome_set,
    time_spec = time_spec,
    run_label = ifelse(nzchar(run_label), run_label, "default"),
    seed = ifelse(is.na(seed_value), NA_integer_, seed_value),
    K = k,
    rows = nrow(df),
    subjects = length(unique(df$ID)),
    rep = rep_n,
    maxiter = maxiter_n,
    elapsed_sec = elapsed,
    loglik = fit$loglik,
    AIC = fit$AIC,
    BIC = fit$BIC,
    conv = fit$conv,
    niter = fit$niter
  )
  write.csv(row, file.path(model_dir, paste0(file_prefix, "_summary.csv")), row.names = FALSE)
  write_lcmm_diagnostics(fit, model_dir, file_prefix)
  all_rows[[length(all_rows) + 1]] <- row
  log_line(paste0("R lcmm finish n=", subset_n, " K=", k, ": BIC=", round(fit$BIC, 3), ", conv=", fit$conv, ", elapsed=", round(elapsed, 1), "s"))
}
write.csv(do.call(rbind, all_rows), file.path(output_root, paste0(file_prefix, "_summary.csv")), row.names = FALSE)



