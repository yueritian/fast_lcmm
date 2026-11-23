# Single-worker lcmm reference with the installed gridsearch algorithm's
# pilot -> largest likelihood -> final estimation, checkpointed after each call.
suppressPackageStartupMessages(library(lcmm))
args <- commandArgs(trailingOnly = TRUE)
input <- args[[1]]; out <- args[[2]]; method <- args[[3]]
rep_n <- as.integer(args[[4]]); pilot_maxiter <- as.integer(args[[5]])
final_maxiter <- as.integer(args[[6]]); minit_maxiter <- as.integer(args[[7]])
seed <- as.integer(args[[8]]); target_k <- as.integer(args[[9]])
dir.create(out, recursive=TRUE, showWarnings=FALSE)
dir.create(file.path(out, "checkpoints"), showWarnings=FALSE)
atomic_rds <- function(value, path) {
  tmp <- paste0(path, ".tmp")
  saveRDS(value, tmp, compress=FALSE)
  if (!file.rename(tmp, path)) stop("Could not commit checkpoint: ", path)
}
event_index <- 0L
event <- function(stage, ...) {
  event_index <<- event_index + 1L
  x <- list(timestamp=format(Sys.time(), "%Y-%m-%dT%H:%M:%S%z"), stage=stage, ...)
  cat(paste(capture.output(str(x, give.attr=FALSE)), collapse=" "), "\n")
  flush.console()
  atomic_rds(x, file.path(out, sprintf("stage_%03d.rds", event_index)))
  cat(paste(capture.output(str(x, give.attr=FALSE)), collapse=" "), "\n",
      file=file.path(out, "events.log"), append=TRUE)
}
df <- read.csv(input, check.names=FALSE)
df <- df[, setdiff(names(df), c("generated_class", "true_class")), drop=FALSE]
df <- df[order(df$ID, df$Time), , drop=FALSE]
df$ID <- as.integer(df$ID)
if (method == "lcmm_linear") {
  fun <- "lcmm"; fixed <- Y ~ Time + I(Time^2); links <- "linear"
} else if (method == "mult_linear_linear") {
  fun <- "multlcmm"; fixed <- Y_cont1 + Y_cont2 ~ Time + I(Time^2)
  links <- c("linear", "linear")
} else if (method == "sicdb_core2") {
  fun <- "multlcmm"; fixed <- log_lactate + log_creatinine ~ Time01 + I(Time01^2)
  links <- rep("linear", 2)
} else if (method == "sicdb_core4") {
  fun <- "multlcmm"
  fixed <- log_lactate + log_creatinine + neg_platelets + neg_pf_ratio ~ Time01 + I(Time01^2)
  links <- rep("linear", 4)
} else stop("Unsupported reference: ", method)
mixture <- if (grepl("^sicdb", method)) ~ Time01 + I(Time01^2) else ~ Time + I(Time^2)
common <- list(fixed=fixed, random=~1, subject="ID", link=links, data=df,
               convB=1e-4, convL=1e-4, convG=1e-4, verbose=TRUE, nproc=1)
atomic_rds(list(R=R.version.string, lcmm=as.character(packageVersion("lcmm")),
  session=sessionInfo(), input=input, subjects=length(unique(df$ID)), rows=nrow(df),
  method=method, K=target_k, starts=rep_n, pilot_maxiter=pilot_maxiter,
  final_maxiter=final_maxiter, minit_maxiter=minit_maxiter, seed=seed,
  conv_thresholds=c(1e-4,1e-4,1e-4), worker_count=1,
  gridsearch_scope="Installed lcmm sequential algorithm, per-call checkpoint instrumentation"),
  file.path(out, "protocol.rds"))
set.seed(seed)
process_started <- proc.time()[["elapsed"]]
fit_seconds <- 0; persistence_seconds <- 0
rows <- list()
save_fit <- function(fit, tag, seconds, stage) {
  t <- proc.time()[["elapsed"]]
  atomic_rds(fit, file.path(out,"checkpoints",paste0(tag,".rds")))
  row <- data.frame(stage=stage, tag=tag, ng=fit$ng, conv=fit$conv,
    loglik=fit$loglik, BIC=fit$BIC, npm=length(fit$best), niter=fit$niter,
    elapsed_fit_sec=seconds, stringsAsFactors=FALSE)
  rows[[length(rows)+1L]] <<- row
  write.csv(do.call(rbind,rows),file.path(out,"progress.csv"),row.names=FALSE)
  persistence_seconds <<- persistence_seconds + proc.time()[["elapsed"]] - t
  event(paste0(stage,"_completed"), tag=tag, conv=fit$conv, loglik=fit$loglik,
        gconv=fit$gconv, niter=fit$niter, elapsed_fit_sec=seconds)
}
fit_call <- function(call_args, tag, stage) {
  # Persist the RNG and call before entering native optimization. A cancelled
  # call can be replayed; completed fits survive independently of later calls.
  atomic_rds(list(args=call_args[setdiff(names(call_args), "data")],
    rng=.Random.seed, input=input, stage=stage),
    file.path(out,"checkpoints",paste0(tag,"_initial.rds")))
  event(paste0(stage,"_begin"), tag=tag)
  t <- proc.time()[["elapsed"]]
  fit <- do.call(fun, call_args, envir=environment())
  seconds <- proc.time()[["elapsed"]] - t
  fit_seconds <<- fit_seconds + seconds
  save_fit(fit,tag,seconds,stage)
  fit
}
tryCatch({
  minit <- fit_call(c(common,list(ng=1L,maxiter=minit_maxiter)), "minit", "minit")
  if (minit$conv != 1L) {
    event("minit_not_converged", conv=minit$conv, mixture_started=FALSE)
    quit(status=2L)
  }
  # Exactly as lcmm::gridsearch(cl=NULL): all pilots use random(minit),
  # choose the largest pilot likelihood, then refine its numeric best vector.
  best <- NULL
  for (i in seq_len(rep_n)) {
    call_args <- c(common,list(ng=target_k,mixture=mixture,
      maxiter=pilot_maxiter,B=substitute(random(minit))))
    fit <- fit_call(call_args,sprintf("pilot_%03d",i),"pilot")
    if (is.null(best) || fit$loglik > best$loglik) {
      best <- fit
      atomic_rds(best,file.path(out,sprintf("best_pilot_%03d.rds",i)))
    }
  }
  final <- fit_call(c(common,list(ng=target_k,mixture=mixture,
    maxiter=final_maxiter,B=best$best)),"final","final")
  model_workflow_sec <- proc.time()[["elapsed"]]-process_started
  write.csv(final$pprob,file.path(out,"r_postprob.csv"),row.names=FALSE)
  write.csv(data.frame(parameter=names(final$best),estimate=as.numeric(final$best)),
    file.path(out,"r_parameters.csv"),row.names=FALSE)
  write.csv(data.frame(method=method,subjects=length(unique(df$ID)),rows=nrow(df),
    markers=length(links),K=target_k,conv=final$conv,loglik=final$loglik,BIC=final$BIC,
    npm=length(final$best),niter=final$niter,fit_sec=fit_seconds,
    initialization_sec=rows[[1]]$elapsed_fit_sec,
    mixture_sec=fit_seconds-rows[[1]]$elapsed_fit_sec,
    checkpoint_io_sec=persistence_seconds,
    workflow_sec=model_workflow_sec,r_workers=1),
    file.path(out,"r_summary.csv"),row.names=FALSE)
  event("completed", conv=final$conv, fit_seconds=fit_seconds)
}, error=function(e) {
  event("error", error=conditionMessage(e))
  quit(status=1L)
})
