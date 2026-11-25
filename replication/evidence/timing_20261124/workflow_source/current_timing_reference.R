# Current benchmark: unchanged native lcmm calls and declared budgets.
# Does not change lcmm functions or the model/search budget.
suppressPackageStartupMessages(library(lcmm))
args <- commandArgs(trailingOnly=TRUE)
input <- args[[1]]; out <- args[[2]]; method <- args[[3]]
mode <- args[[4]]; workers <- as.integer(args[[5]])
rep_n <- as.integer(args[[6]]); seed <- as.integer(args[[7]])
dir.create(out,recursive=TRUE,showWarnings=FALSE)
atomic <- function(value,path) { tmp<-paste0(path,'.tmp'); saveRDS(value,tmp); file.rename(tmp,path) }
df <- read.csv(input)
df <- df[,!names(df)%in%c('generated_class','true_class'),drop=FALSE]
print(tools::md5sum(input))
if(method=='lcmm_linear') {
  model_fun <- 'lcmm'; fixed <- Y ~ Time + I(Time^2); links <- 'linear'
} else if(method=='mult_linear_linear') {
  model_fun <- 'multlcmm'; fixed <- Y_cont1 + Y_cont2 ~ Time + I(Time^2); links <- c('linear','linear')
} else if(method=='sicdb_core2') {
  model_fun <- 'multlcmm'; fixed <- log_lactate + log_creatinine ~ Time01 + I(Time01^2); links <- c('linear','linear')
} else stop('Unsupported method')
mixture <- if(method=='sicdb_core2') ~ Time01 + I(Time01^2) else ~ Time + I(Time^2)
parallel_n <- if(mode=='model') workers else 1L
counter <- 0L
# gridsearch evaluates its model call on workers. This wrapper preserves the
# unevaluated B expression, and saves each completed native call independently.
recorded_model <- function(...) {
  counter <<- counter+1L
  call <- match.call(expand.dots=TRUE)
  call[[1]] <- as.name(model_fun)
  tag <- paste0(Sys.getpid(),'_',counter)
  cat(format(Sys.time(),tz='Asia/Shanghai'), 'call_begin',tag,'maxiter',call$maxiter,'\n'); flush.console()
  atomic(list(call=call,rng=.Random.seed),file.path(out,paste0('initial_',tag,'.rds')))
  t <- proc.time()[['elapsed']]
  fit <- eval(call,envir=parent.frame())
  elapsed <- proc.time()[['elapsed']]-t
  atomic(fit,file.path(out,paste0('fit_',tag,'.rds')))
  write.csv(data.frame(tag=tag,K=fit$ng,conv=fit$conv,BIC=fit$BIC,
    maxiter=call$maxiter,elapsed_sec=elapsed),file.path(out,paste0('call_',tag,'.csv')),row.names=FALSE)
  cat(format(Sys.time(),tz='Asia/Shanghai'), 'call_completed',tag,'conv',fit$conv,'seconds',elapsed,'\n'); flush.console()
  fit
}
cl <- NULL
set.seed(seed)
atomic(list(session=sessionInfo(),lcmm=as.character(packageVersion('lcmm')),input=input,
  mode=mode,workers=workers,seed=seed,rep=rep_n,pilot_maxiter=10L,final_maxiter=100L,
  minit_maxiter=100L,model_nproc=parallel_n,
  RNG_note=if(mode=='starts') 'Native gridsearch uses cluster RNG streams; starts not asserted identical to sequential run' else 'Same sequential random seed, model nproc changed'),file.path(out,'PROTOCOL.rds'))
started <- proc.time()[['elapsed']]
init_started <- proc.time()[['elapsed']]
cat(format(Sys.time(),tz='Asia/Shanghai'),'initialization_begin','nproc',parallel_n,'\n');flush.console()
minit <- do.call(model_fun,list(fixed=fixed,random=~1,subject='ID',link=links,data=df,
  ng=1,maxiter=100,convB=1e-4,convL=1e-4,convG=1e-4,nproc=parallel_n,verbose=FALSE))
initialization_sec <- proc.time()[['elapsed']]-init_started
atomic(minit,file.path(out,'minit.rds'))
cat(format(Sys.time(),tz='Asia/Shanghai'),'initialization_completed','conv',minit$conv,'seconds',initialization_sec,'\n');flush.console()
if(minit$conv!=1) stop('Initialization not converged; saved minit retained')
if(mode=='starts') {
  cluster_started <- proc.time()[['elapsed']]
  cl <- parallel::makeCluster(workers,outfile=file.path(out,'cluster.log'))
  parallel::clusterExport(cl,c('recorded_model','atomic','model_fun','counter','out'),envir=environment())
  worker_environment <- parallel::clusterEvalQ(cl, list(pid=Sys.getpid(),threads=Sys.getenv(c('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'))))
  atomic(worker_environment,file.path(out,'worker_environment.rds'))
  cluster_start_sec <- proc.time()[['elapsed']]-cluster_started
} else cluster_start_sec <- 0
tryCatch({
  # Embed fixed formula/link values: gridsearch exports df/minit, but does not
  # automatically export arbitrary symbols referenced by its model call.
  call <- substitute(gridsearch(m=recorded_model(fixed=FIXED,mixture=MIX,random=~1,subject='ID',
    ng=2,link=LINK,data=df,maxiter=100,convB=1e-4,convL=1e-4,convG=1e-4,
    nproc=NPROC,verbose=FALSE),rep=REP,maxiter=10,minit=minit,cl=cl),
    list(FIXED=fixed,MIX=mixture,LINK=links,NPROC=parallel_n,REP=rep_n))
  final <- eval(call)
  atomic(final,file.path(out,'final.rds'))
  final$pprob |> write.csv(file.path(out,'postprob.csv'),row.names=FALSE)
  workflow_sec <- proc.time()[['elapsed']]-started
  call_paths <- list.files(out,pattern='^call_.*[.]csv$',full.names=TRUE)
  calls <- do.call(rbind,lapply(call_paths,read.csv))
  pilots <- calls[calls$maxiter==10,,drop=FALSE]
  row <- data.frame(method=method,parallel_type=mode,workers=workers,nproc=parallel_n,
    rep=rep_n,K=2,N=length(unique(df$ID)),L=nrow(df),conv=final$conv,BIC=final$BIC,
    loglik=final$loglik,workflow_sec=workflow_sec,initialization_sec=initialization_sec,
    cluster_start_sec=cluster_start_sec,completed_pilots=nrow(pilots),
    mean_pilot_elapsed_sec=mean(pilots$elapsed_sec),sum_pilot_elapsed_sec=sum(pilots$elapsed_sec),
    seed=seed,R=R.version.string,lcmm=as.character(packageVersion('lcmm')),
    npm=length(final$best),OMP_THREADS=Sys.getenv('OMP_NUM_THREADS'),MKL_THREADS=Sys.getenv('MKL_NUM_THREADS'))
  write.csv(row,file.path(out,'RESULT.csv'),row.names=FALSE)
  print(row)
  print(tools::md5sum(input))
  print(sessionInfo())
},finally={ if(!is.null(cl)) parallel::stopCluster(cl) })
