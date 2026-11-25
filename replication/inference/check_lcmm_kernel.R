# Independent derivatives of lcmm's actual Fortran likelihood at a fixed point.
# A local closure intercepts mla before it can optimize. The installed package
# and all saved models remain unchanged; no fitting routine is executed.
args <- commandArgs(trailingOnly=TRUE);stopifnot(length(args)==3L)
suppressPackageStartupMessages(library(lcmm))
endpoint <- args[[1]];d <- read.csv(args[[2]]);out <- args[[3]]
dir.create(out,recursive=TRUE,showWarnings=FALSE)
cfg <- read.csv(file.path(endpoint,'config.csv'),stringsAsFactors=FALSE)
cfg <- setNames(as.list(cfg$value),cfg$field)
point <- read.csv(file.path(endpoint,'endpoint.csv'))$estimate
capture <- new.env(parent=emptyenv())
local_environment <- new.env(parent=environment(lcmm::multlcmm))
local_environment$mla <- function(b,m,fn,...) {
  passed <- list(...)
  passed <- passed[intersect(names(passed),names(formals(fn)))]
  capture$point <- b
  capture$loglik <- function(v) do.call(fn,c(list(b=v),passed))
  stop(structure(list(message='Prepared likelihood; optimizer intercepted',call=NULL),
                 class=c('prepared_likelihood','error','condition')))
}
prepare <- lcmm::multlcmm
environment(prepare) <- local_environment
settings <- list(fixed=as.formula(cfg$fixed),random=as.formula(cfg$random),
  subject=cfg$subject,ng=as.integer(cfg$ng),link=strsplit(cfg$links,';',fixed=TRUE)[[1]],
  data=d,B=point,epsY=as.numeric(cfg$epsY),maxiter=1L,nproc=1L,verbose=FALSE)
if(as.integer(cfg$ng)>1L) settings$mixture <- as.formula(cfg$mixture)
tryCatch(do.call(prepare,settings),prepared_likelihood=function(e)NULL)
stopifnot(exists('loglik',envir=capture,inherits=FALSE),identical(as.numeric(capture$point),as.numeric(point)))
nll <- function(v) -capture$loglik(v)
cat('lcmm likelihood prepared; optimization intercepted. Fixed logLik:',-nll(point),'\n');flush.console()
checks <- list()
for(step in c(.01,.001)) {
 H <- numDeriv::hessian(nll,point,method='Richardson',method.args=list(d=step,r=4))
 V <- solve(H)
 se <- sqrt(diag(V));reference <- read.csv(file.path(endpoint,'endpoint.csv'))$Fast_SE
 write.csv(H,file.path(out,paste0('information_',step,'.csv')),row.names=FALSE)
 write.csv(data.frame(position=seq_along(point),estimate=point,Fast_SE=reference,
    lcmm_kernel_SE=se,relative_difference=abs(se-reference)/pmax(reference,1e-12)),
    file.path(out,paste0('comparison_',step,'.csv')),row.names=FALSE)
 checks[[as.character(step)]] <- data.frame(step=step,max_SE_relative_difference=max(abs(se-reference)/pmax(reference,1e-12)),
    median_SE_relative_difference=median(abs(se-reference)/pmax(reference,1e-12)),loglik=-nll(point),optimizer_calls=0L)
}
write.csv(do.call(rbind,checks),file.path(out,'summary.csv'),row.names=FALSE)
cat('Actual lcmm kernel derivative checks completed; optimizer calls: 0\n')
