"""Current FastLCMM n500 replay against frozen R, with durable per-start records."""
from __future__ import annotations
import argparse
import csv
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import runpy
import shutil
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'src'))
sys.path.insert(0,str(ROOT/'validation'))
from run_logged_job import atomic_json,now

CASES=['lcmm_linear','lcmm_beta','lcmm_splines']

def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()

def clean(value):
    if isinstance(value,dict):return {str(k):clean(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):return [clean(v) for v in value]
    if hasattr(value,'item'):
        try:value=value.item()
        except (ValueError,RuntimeError):return str(value)
    if isinstance(value,float) and not math.isfinite(value):return None
    return value

def child(output,case):
    import torch
    import fast_lcmm
    out=Path(output)
    checkpoints=out/'checkpoints'
    checkpoints.mkdir(exist_ok=False)
    counter=0
    checkpoint_seconds=0.0
    def event(record):
        with (out/'start_events.jsonl').open('a',encoding='utf-8') as f:
            f.write(json.dumps(clean(record),ensure_ascii=False)+'\n');f.flush();os.fsync(f.fileno())
        print(json.dumps(clean(record),ensure_ascii=False),flush=True)
    def save(model,path,stage,index):
        nonlocal checkpoint_seconds
        started=time.perf_counter()
        tmp=path.with_suffix('.pt.tmp')
        payload={'state_dict':{k:v.detach().cpu().clone() for k,v in model.state_dict().items()},
                 'case':case,'K':int(model.K),'ordinal':index,'stage':stage,
                 'dtypes':sorted({str(v.dtype) for v in model.state_dict().values()})}
        with tmp.open('wb') as f:torch.save(payload,f);f.flush();os.fsync(f.fileno())
        os.replace(tmp,path)
        checkpoint_seconds+=time.perf_counter()-started
    def wrap(original,module_name):
        def run(model,*args,**kwargs):
            nonlocal counter
            counter+=1
            index=counter
            save(model,checkpoints/f'initial_{index:03d}.pt','initial',index)
            event({'event':'start_begin','ordinal':index,'K':int(model.K),'module':module_name,'timestamp':now()})
            try:result=original(model,*args,**kwargs)
            except BaseException as exc:
                save(model,checkpoints/f'interrupted_{index:03d}.pt','interrupted',index)
                event({'event':'start_error','ordinal':index,'K':int(model.K),'error':repr(exc),'timestamp':now()})
                raise
            save(model,checkpoints/f'finished_{index:03d}.pt','finished',index)
            diagnostics=result[3] if len(result)>3 else getattr(model,'_optimization_diagnostics',{})
            event({'event':'start_finished','ordinal':index,'K':int(model.K),'loglik':result[0],
                   'converged':result[1],'niter':result[2],'diagnostics':diagnostics,'timestamp':now()})
            return result
        return run
    for name in ['fast_lcmm._fit','fast_lcmm._multlcmm','fast_lcmm._lcmm']:
        mod=importlib.import_module(name)
        mod._fit_one=wrap(mod._fit_one,name)
    completed_calls=0
    def capture_api(original):
        def fitted(*args,**kwargs):
            nonlocal completed_calls
            result=original(*args,**kwargs)
            completed_calls+=1
            path=out/f'fitted_result_{completed_calls:02d}_K{result.ng}.pt'
            tmp=path.with_suffix('.pt.tmp')
            with tmp.open('wb') as f:
                torch.save(result,f);f.flush();os.fsync(f.fileno())
            os.replace(tmp,path)
            return result
        return fitted
    for name in ['hlme','lcmm','multlcmm']:
        setattr(fast_lcmm,name,capture_api(getattr(fast_lcmm,name)))
    multi=case.startswith('mult_')
    driver=ROOT/'validation/benchmarks'/('multi_marker_suite' if multi else 'synthetic_method_suite')/'run_fast_lcmm.py'
    atomic_json(out/'runtime_manifest.json',{'python':sys.version,'torch':torch.__version__,
        'cuda':torch.version.cuda,'device':torch.cuda.get_device_name(0),'fast_lcmm':fast_lcmm.__version__,
        'torch_threads':torch.get_num_threads(),'driver_sha256':sha(driver),'runner_sha256':sha(Path(__file__)),'R_execution':False,
        'dtype_protocol':'explicit float64' if multi else 'existing single-model driver default; actual start dtype logged',
        'checkpoint_timing':'per-start persistence included in driver timing; archive R has different logging'})
    sys.argv=[str(driver),'--input',str(out/'input.csv'),'--out',str(out),'--methods',case,
              '--ng','2','--rep','50','--maxiter','10','--device','cuda','--seed','13']
    if multi:sys.argv+=['--dtype','float64','--start-strategies','lcmm_gridsearch_like']
    try:runpy.run_path(str(driver),run_name='__main__')
    finally:atomic_json(out/'checkpoint_accounting.json',{'starts_called':counter,'checkpoint_io_sec':checkpoint_seconds,'R_execution':False})

def controller(root):
    import psutil
    root=Path(root)
    root.mkdir(parents=True,exist_ok=False)
    engine={p.relative_to(ROOT).as_posix():sha(p) for p in sorted((ROOT/'src/fast_lcmm').glob('*.py'))}
    atomic_json(root/'protocol.json',{'started':now(),'cases':CASES,'subjects':500,'K':2,
        'rep':50,'maxiter':10,'device':'cuda','seed':13,'R_execution':False,'R_workers_archived':4,
        'engine_sha256':engine,'current_vs_archived':'cached R timing is descriptive, not contemporaneous',
        'excluded':['mult_linear_beta: archived R conv2'],'runner_sha256':sha(Path(__file__))})
    progress=[]
    base=ROOT/'validation/reports/benchmarks/formal_rerun_20260627/main_parity'
    for case in CASES:
        if psutil.virtual_memory().available<4*1024**3:
            atomic_json(root/'paused_resources.json',{'timestamp':now(),'next_case':case,'reason':'available_RAM_below_4GiB','completed':progress})
            print('Stopped before new case: available RAM below 4GiB',flush=True)
            return 2
        multi=case.startswith('mult_')
        source=base/('multi_n500_t24_moderate_k2_rep50_maxiter10_rworkers4' if multi else 'single_n500_t24_moderate_k2_rep50_maxiter10_rworkers4')/case
        destination=root/'cases'/case
        destination.mkdir(parents=True,exist_ok=False)
        hashes={}
        for p in source.iterdir():
            if p.name in ('input.csv','r_summary.csv') or p.name.endswith(('_r_parameters.csv','_r_postprob.csv')):
                shutil.copy2(p,destination/p.name);hashes[p.name]=sha(p)
        atomic_json(destination/'source_manifest.json',{'source':str(source),'sha256':hashes,'R_execution':False})
        command=[sys.executable,str(ROOT/'validation/paper1/run_logged_job.py'),'--out',str(root),
                 '--job',case,'--timeout','900','--max-rss-gib','4','--',sys.executable,'-u',str(Path(__file__)),
                 '--child','--out',str(destination),'--case',case]
        print(json.dumps({'case':case,'state':'starting','timestamp':now()}),flush=True)
        with (root/'controller.log').open('ab',buffering=0) as f:
            code=subprocess.call(command,cwd=ROOT,stdout=f,stderr=f,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        record={'case':case,'process_exit':code,'finished':now(),'R_execution':False}
        summary=destination/'comparison_summary.csv'
        if summary.exists():
            with summary.open(encoding='utf-8-sig',newline='') as f:record['metrics']=next(csv.DictReader(f))
        progress.append(record)
        atomic_json(root/'progress.json',progress)
        print(json.dumps(record,ensure_ascii=False),flush=True)
        if code:return code
    atomic_json(root/'completed.json',{'finished':now(),'case_count':len(progress),'R_execution':False,
        'engine_unchanged':all(sha(ROOT/p)==v for p,v in engine.items()),'results':progress})
    return 0

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--out',required=True);parser.add_argument('--child',action='store_true');parser.add_argument('--case')
    args=parser.parse_args()
    if args.child:child(args.out,args.case)
    else:raise SystemExit(controller(args.out))
