"""One resource-guarded native R parallel experiment per invocation.

No result is combined with published single-worker timings as a new paired run.
"""
import argparse
from pathlib import Path
import sys
import time
from common import ROOT,HERE,load,sha,write,fresh_out,job,finish

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--case',choices=['lcmm_linear','mult_linear_linear','sicdb_core2'],required=True)
    p.add_argument('--mode',choices=['model','starts'],required=True)
    p.add_argument('--workers',type=int,choices=[1,2,4,8,16],required=True)
    p.add_argument('--rscript',default='Rscript')
    p.add_argument('--input',type=Path,required=True)
    p.add_argument('--authorized-sicdb',action='store_true')
    p.add_argument('--out')
    p.add_argument('--timeout-sec',type=float,default=3600)
    p.add_argument('--max-rss-gib',type=float,default=3)
    p.add_argument('--estimated-worker-mib',type=float,default=225,
                   help='Conservative launch estimate; change only after a recorded smaller-worker calibration')
    a=p.parse_args()
    a.input=a.input.resolve()
    if a.case=='sicdb_core2' and not a.authorized_sicdb:
        p.error('Independent SICdb authorization must be explicitly declared')
    import psutil
    available=psutil.virtual_memory().available/2**30
    # Estimate process-launch headroom before launching any R worker. Actual
    # aggregate RSS and 1 GiB free-RAM floor are enforced by the job supervisor.
    if a.estimated_worker_mib<=0:
        p.error('Worker launch estimate must be positive')
    needed=max(3.25,1.5+a.estimated_worker_mib*a.workers/1024)
    estimated_tree_gib=.5+a.estimated_worker_mib*a.workers/1024
    started=time.perf_counter()
    out=fresh_out(a.out,'R_'+a.case+'_'+a.mode+str(a.workers))
    seed={'lcmm_linear':20260719,'mult_linear_linear':20260613,'sicdb_core2':20260703}[a.case]
    rep=5 if a.case=='sicdb_core2' else 50
    protocol=dict(arguments=vars(a)|{'input':str(a.input)},input_sha256=sha(a.input),seed=seed,
        R_helper_sha256=sha(HERE/'r_parallel_reference.R'),controller_sha256=sha(Path(__file__)),
        rep=rep,free_RAM_GiB=available,minimum_start_GiB=needed,estimated_process_tree_GiB=estimated_tree_gib,
        timing='Complete model workflow including initialization, cluster startup and checkpoint writes; R package loading excluded',
        per_start_time='Arithmetic mean of actual pilot elapsed times, not workflow/rep',
        same_numerical_starts_asserted=False,
        reason='Native gridsearch cl changes the RNG stream; same models, input and budget are retained')
    write(out/'PROTOCOL.json',protocol)
    error=None
    try:
        if estimated_tree_gib>a.max_rss_gib:
            raise RuntimeError(f'Resource preflight: estimated process-tree RSS {estimated_tree_gib:.2f} GiB exceeds declared {a.max_rss_gib:.2f} GiB budget; no R launched')
        if available<needed:
            raise RuntimeError(f'Resource preflight: {available:.2f} GiB free, need {needed:.2f}; no R launched')
        job(out,'R',[a.rscript,'--vanilla',HERE/'r_parallel_reference.R',a.input,out/'native',a.case,
            a.mode,a.workers,rep,seed],a.timeout_sec,a.max_rss_gib,allow_r=True)
        import csv
        with (out/'native/RESULT.csv').open(encoding='utf-8-sig',newline='') as f:
            result=next(csv.DictReader(f))
        finish(out,started,state='completed',input_sha256=sha(a.input),seed=seed,result=result,
            paired_Fast_result=False,existing_tables_overwritten=False)
    except BaseException as exc:
        error=repr(exc)
        finish(out,started,state='stopped',error=error,input_sha256=sha(a.input),seed=seed,
               result=None,existing_tables_overwritten=False)
        raise

if __name__=='__main__':
    main()
