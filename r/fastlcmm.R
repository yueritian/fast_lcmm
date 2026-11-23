# Lightweight R interface for FastLCMM through reticulate.
#
# This file is intentionally sourceable rather than a full R package. It gives
# R users a quick bridge to the Python FastLCMM API while keeping the primary
# implementation and validation in Python.

.fastlcmm_module <- NULL

fastlcmm_configure <- function(python = NULL, envname = NULL, condaenv = NULL) {
  if (!requireNamespace("reticulate", quietly = TRUE)) {
    stop("Package 'reticulate' is required. Install it with install.packages('reticulate').",
         call. = FALSE)
  }
  if (!is.null(python)) {
    reticulate::use_python(python, required = TRUE)
  } else if (!is.null(envname)) {
    reticulate::use_virtualenv(envname, required = TRUE)
  } else if (!is.null(condaenv)) {
    reticulate::use_condaenv(condaenv, required = TRUE)
  }
  .fastlcmm_module <<- reticulate::import("fast_lcmm", convert = FALSE)
  invisible(.fastlcmm_module)
}

fastlcmm_module <- function() {
  if (is.null(.fastlcmm_module)) {
    fastlcmm_configure()
  }
  .fastlcmm_module
}

fastlcmm_available <- function() {
  tryCatch({
    fastlcmm_module()
    TRUE
  }, error = function(e) FALSE)
}

fastlcmm_version <- function() {
  mod <- fastlcmm_module()
  reticulate::py_to_r(mod$`__version__`)
}

fastlcmm_simulate_lcmm <- function(n_subjects = 200,
                                   n_timepoints = 24,
                                   n_classes = 2,
                                   seed = 20260613) {
  mod <- fastlcmm_module()
  reticulate::py_to_r(mod$simulate_lcmm(
    n_subjects = as.integer(n_subjects),
    n_timepoints = as.integer(n_timepoints),
    n_classes = as.integer(n_classes),
    seed = as.integer(seed)
  ))
}

fastlcmm_hlme <- function(data,
                          fixed,
                          subject,
                          ng = 1,
                          random = "~ 1",
                          mixture = NULL,
                          classmb = NULL,
                          rep = 20,
                          maxiter = 10,
                          device = "cpu",
                          seed = 13,
                          verbose = FALSE,
                          ...) {
  mod <- fastlcmm_module()
  kwargs <- list(
    data = data,
    fixed = fixed,
    subject = subject,
    ng = as.integer(ng),
    random = random,
    rep = as.integer(rep),
    maxiter = as.integer(maxiter),
    device = device,
    seed = as.integer(seed),
    verbose = verbose
  )
  if (!is.null(mixture)) kwargs$mixture <- mixture
  if (!is.null(classmb)) kwargs$classmb <- classmb
  extra <- list(...)
  kwargs <- c(kwargs, extra)
  do.call(mod$hlme, kwargs)
}

fastlcmm_lcmm <- function(data,
                          fixed,
                          subject,
                          ng = 1,
                          random = "~ 1",
                          mixture = NULL,
                          link = "linear",
                          rep = 20,
                          maxiter = 10,
                          device = "cpu",
                          seed = 13,
                          verbose = FALSE,
                          ...) {
  mod <- fastlcmm_module()
  kwargs <- list(
    data = data,
    fixed = fixed,
    subject = subject,
    ng = as.integer(ng),
    random = random,
    link = link,
    rep = as.integer(rep),
    maxiter = as.integer(maxiter),
    device = device,
    seed = as.integer(seed),
    verbose = verbose
  )
  if (!is.null(mixture)) kwargs$mixture <- mixture
  extra <- list(...)
  kwargs <- c(kwargs, extra)
  do.call(mod$lcmm, kwargs)
}

fastlcmm_multlcmm <- function(data,
                              fixed,
                              subject,
                              ng = 1,
                              random = "~ 1",
                              mixture = NULL,
                              link = "linear",
                              rep = 20,
                              maxiter = 10,
                              B = NULL,
                              optimizer_strategy = "staged",
                              start_strategies = NULL,
                              gh_nodes = 20,
                              device = "cpu",
                              dtype = "auto",
                              seed = 917,
                              verbose = FALSE,
                              ...) {
  mod <- fastlcmm_module()
  kwargs <- list(
    data = data,
    fixed = fixed,
    subject = subject,
    ng = as.integer(ng),
    random = random,
    link = link,
    rep = as.integer(rep),
    maxiter = as.integer(maxiter),
    optimizer_strategy = optimizer_strategy,
    gh_nodes = as.integer(gh_nodes),
    device = device,
    dtype = dtype,
    seed = as.integer(seed),
    verbose = verbose
  )
  if (!is.null(mixture)) kwargs$mixture <- mixture
  if (!is.null(B)) kwargs$B <- B
  if (!is.null(start_strategies)) kwargs$start_strategies <- start_strategies
  extra <- list(...)
  kwargs <- c(kwargs, extra)
  do.call(mod$multlcmm, kwargs)
}

fastlcmm_postprob <- function(fit) {
  mod <- fastlcmm_module()
  reticulate::py_to_r(mod$postprob(fit))
}

fastlcmm_bic <- function(fit) {
  as.numeric(reticulate::py_to_r(fit$BIC))
}

fastlcmm_loglik <- function(fit) {
  as.numeric(reticulate::py_to_r(fit$loglik))
}

fastlcmm_summary <- function(fit) {
  fit$summary()
  invisible(fit)
}
