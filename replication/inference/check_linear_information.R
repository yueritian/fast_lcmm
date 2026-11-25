# Independent R Gaussian rank-one likelihood + Richardson information.
# Diagnostic only: reads a saved fit, evaluates derivatives, never optimizes.
args <- commandArgs(trailingOnly=TRUE)
stopifnot(length(args)==3L)
suppressPackageStartupMessages(library(lcmm))
m <- readRDS(args[[1]])
d <- read.csv(args[[2]])
out <- args[[3]];dir.create(out,recursive=TRUE,showWarnings=FALSE)
writeLines(capture.output(str(m,max.level=1)),file.path(out,'saved_structure.txt'))
stopifnot(m$conv==1L,all(m$linktype==0))
K <- m$ng; M <- length(m$linktype)
outcomes <- all.vars(m$call$fixed)[seq_len(M)]
id <- as.character(m$call$subject)
id <- gsub('"','',id,fixed=TRUE)
if(!(id %in% names(d))) stop('Saved subject column not found')
d <- d[order(d[[id]]),]
X <- model.matrix(delete.response(terms(m$call$fixed)),d)
Y <- as.matrix(d[outcomes]);p <- ncol(X)
unit <- match(d[[id]],unique(d[[id]]));count <- as.numeric(rowsum(rep(1,nrow(d)),unit))
estimate <- as.numeric(estimates(m,cholesky=TRUE))
stopifnot(length(estimate)==(K-1)+(K*p-1)+M+2*M)
nll <- function(b) {
 offset <- 0L
 take <- function(n) {ans<-b[offset+seq_len(n)];offset<<-offset+n;ans}
 logits <- c(if(K>1)take(K-1) else numeric(0),0)
 logpi <- logits-max(logits)-log(sum(exp(logits-max(logits))))
 beta <- matrix(0,K,p)
 if(K>1) beta[-1,1] <- take(K-1)
 for(j in seq.int(2,p)) beta[,j] <- take(K)
 sigma <- take(M)
 link <- matrix(take(2*M),nrow=2)
 gy <- sweep(sweep(Y,2,link[1,],'-'),2,link[2,],'/')
 inv <- 1/sigma^2
 totalinv <- count*sum(inv)
 logdet <- count*sum(log(sigma^2))+log1p(totalinv)
 ll <- matrix(0,length(count),K)
 for(k in seq_len(K)) {
   residual <- gy-as.numeric(X%*%beta[k,])
   s1 <- as.numeric(rowsum(as.numeric(residual%*%inv),unit))
   s2 <- as.numeric(rowsum(as.numeric((residual^2)%*%inv),unit))
   ll[,k] <- -.5*(count*M*log(2*pi)+logdet+s2-s1^2/(1+totalinv))+logpi[k]
 }
 maxima <- apply(ll,1,max)
 -(sum(maxima+log(rowSums(exp(ll-maxima))))-nrow(d)*sum(log(abs(link[2,]))))
}
cat('Independent Gaussian likelihood:',-nll(estimate),'stored lcmm:',m$loglik,'\n');flush.console()
information <- numDeriv::hessian(nll,estimate,method='Richardson')
V <- solve(information)
write.csv(information,file.path(out,'information.csv'),row.names=FALSE)
write.csv(V,file.path(out,'vcov.csv'),row.names=FALSE)
write.csv(data.frame(position=seq_along(estimate),estimate=estimate,
 SE_independent_R=sqrt(diag(V)),SE_stored_lcmm=sqrt(diag(VarCov(m)))),
 file.path(out,'standard_errors.csv'),row.names=FALSE)
write.csv(data.frame(independent_loglik=-nll(estimate),stored_loglik=m$loglik,
                    min_eigenvalue=min(eigen(information,symmetric=TRUE)$values)),
          file.path(out,'summary.csv'),row.names=FALSE)
cat('Independent information check completed; optimizer calls: 0\n')
