# Review only: fixed saved R endpoint, no fitting, optimizer intercepted.
args <- commandArgs(trailingOnly=TRUE);stopifnot(length(args)==3L)
suppressPackageStartupMessages(library(lcmm))
m <- readRDS(args[[1]]);d <- read.csv(args[[2]]);out <- args[[3]]
dir.create(out,recursive=TRUE,showWarnings=FALSE)
stopifnot(m$conv==1L,all(m$linktype==0))
point <- as.numeric(estimates(m,cholesky=TRUE));stored <- VarCov(m)
capture <- new.env(parent=emptyenv())
local_environment <- new.env(parent=environment(lcmm::multlcmm))
local_environment$mla <- function(b,m,fn,...) {
  passed <- list(...);passed <- passed[intersect(names(passed),names(formals(fn)))]
  capture$point <- b;capture$loglik <- function(v) do.call(fn,c(list(b=v),passed))
  stop(structure(list(message='Optimizer intercepted before execution',call=NULL),
                 class=c('review_prepared','error','condition')))
}
prepare <- lcmm::multlcmm;environment(prepare) <- local_environment
settings <- list(fixed=m$call$fixed,mixture=m$call$mixture,random=m$call$random,
 subject=as.character(m$call$subject),ng=m$ng,link=rep('linear',length(m$linktype)),data=d,
 B=point,maxiter=1L,nproc=1L,verbose=FALSE)
tryCatch(do.call(prepare,settings),review_prepared=function(e)NULL)
stopifnot(exists('loglik',envir=capture,inherits=FALSE),identical(as.numeric(capture$point),point))
nll <- function(b)-capture$loglik(b)
stopifnot(abs(-nll(point)-m$loglik)<1e-7)
deriva <- get('deriva',asNamespace('marqLevAlg'))
writeLines(deparse(deriva),file.path(out,'deriva_installed_source.txt'))
# deriva returns negative second derivatives of a maximized objective.
native <- deriva(nproc=1,b=point,funcpa=capture$loglik)
p <- length(point);h <- matrix(0,p,p)
h[upper.tri(h,diag=TRUE)] <- native$v[seq_len(p*(p+1)/2)]
h <- t(h);h[upper.tri(h,diag=TRUE)] <- native$v[seq_len(p*(p+1)/2)]
native_cov <- solve(h)
stopifnot(min(eigen(h,symmetric=TRUE)$values)>0,all(is.finite(native_cov)),all(diag(native_cov)>0))
write.csv(h,file.path(out,'native_information.csv'),row.names=FALSE)
write.csv(native_cov,file.path(out,'native_recomputed_vcov.csv'),row.names=FALSE)
write.csv(stored,file.path(out,'stored_vcov.csv'),row.names=FALSE)
summary <- list()
se_stored <- sqrt(diag(stored));se_native <- sqrt(diag(native_cov))
for(step in c(.01,.001)) {
 information <- numDeriv::hessian(nll,point,method='Richardson',method.args=list(d=step,r=4))
 covariance <- solve(information);se <- sqrt(diag(covariance))
 write.csv(covariance,file.path(out,paste0('Richardson_vcov_',step,'.csv')),row.names=FALSE)
 write.csv(data.frame(position=seq_len(p),estimate=point,SE_stored=se_stored,
    SE_native=se_native,SE_Richardson=se,
    stored_over_Richardson_relative=abs(se_stored-se)/se,
    native_over_stored_relative=abs(se_native-se_stored)/se_stored),
    file.path(out,paste0('comparison_',step,'.csv')),row.names=FALSE)
 summary[[as.character(step)]] <- data.frame(step=step,loglik=-nll(point),stored_loglik=m$loglik,
    max_native_stored_SE_relative=max(abs(se_native-se_stored)/se_stored),
    median_native_stored_SE_relative=median(abs(se_native-se_stored)/se_stored),
    max_stored_Richardson_SE_relative=max(abs(se_stored-se)/se),
    median_stored_Richardson_SE_relative=median(abs(se_stored-se)/se),
    native_information_min_eigen=min(eigen(h,symmetric=TRUE)$values),
    Richardson_information_min_eigen=min(eigen(information,symmetric=TRUE)$values),
    max_Richardson_gradient=max(abs(numDeriv::grad(nll,point))),optimizer_calls=0L)
}
write.csv(do.call(rbind,summary),file.path(out,'SUMMARY.csv'),row.names=FALSE)
writeLines(capture.output(sessionInfo()),file.path(out,'session.txt'))
cat('Saved endpoint and covariance derivative comparison completed; optimizer calls: 0\n')
