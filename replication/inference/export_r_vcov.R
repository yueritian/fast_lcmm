# Read an existing fitted object. No fitting/search function is called.
args <- commandArgs(trailingOnly=TRUE)
stopifnot(length(args)==2L)
input <- normalizePath(args[[1]],mustWork=TRUE)
out <- args[[2]]
dir.create(out,recursive=TRUE,showWarnings=FALSE)
suppressPackageStartupMessages(library(lcmm))
m <- readRDS(input)
stopifnot(m$conv==1L)
est <- estimates(m,cholesky=TRUE)
V <- as.matrix(VarCov(m))
stopifnot(length(est)==nrow(V),nrow(V)==ncol(V),all(is.finite(est)),all(is.finite(V)))
write.csv(data.frame(position=seq_along(est),r_name=names(est),estimate=as.numeric(est)),
          file.path(out,'estimates.csv'),row.names=FALSE)
write.csv(V,file.path(out,'vcov.csv'),row.names=FALSE)
write.csv(m$pprob,file.path(out,'postprob.csv'),row.names=FALSE)
write.csv(data.frame(conv=m$conv,loglik=m$loglik,parameters=length(est),
                    max_asymmetry=max(abs(V-t(V))),lcmm=as.character(packageVersion('lcmm'))),
          file.path(out,'summary.csv'),row.names=FALSE)
writeLines(capture.output(sessionInfo()),file.path(out,'session.txt'))
cat('Read-only covariance export completed; no fits performed.\n')
print(tools::md5sum(input))
