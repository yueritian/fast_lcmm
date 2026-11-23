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

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'src'))
sys.path.insert(0,str(ROOT/'validation'))
sys.path.insert(0,str(ROOT/'validation/paper1'))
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

def child(output,case,device,rep,maxiter,seed):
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
        'cuda':torch.version.cuda,'device':torch.cuda.get_device_name(0) if device == 'cuda' else 'cpu','fast_lcmm':fast_lcmm.__version__,
        'torch_threads':torch.get_num_threads(),'driver_sha256':sha(driver),'runner_sha256':sha(Path(__file__)),'R_execution':False,'input_sha256':sha(out/'input.csv'),
        'dtype_protocol':'explicit float64' if multi else 'existing single-model driver default; actual start dtype logged',
        'checkpoint_timing':'per-start persistence included in driver timing; archive R has different logging'})
    sys.argv=[str(driver),'--input',str(out/'input.csv'),'--out',str(out),'--methods',case,
              '--ng','2','--rep',str(rep),'--maxiter',str(maxiter),'--device',device,'--seed',str(seed)]
    if multi:sys.argv+=['--dtype','float64','--start-strategies','lcmm_gridsearch_like']
    try:runpy.run_path(str(driver),run_name='__main__')
    finally:atomic_json(out/'checkpoint_accounting.json',{'starts_called':counter,'checkpoint_io_sec':checkpoint_seconds,'R_execution':False})

if __name__ == '__main__':
    parser=argparse.ArgumentParser(description='Run one public synthetic case with retained per-start checkpoints.')
    parser.add_argument('--out',required=True)
    parser.add_argument('--case',required=True)
    parser.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    parser.add_argument('--rep',type=int,required=True)
    parser.add_argument('--maxiter',type=int,required=True)
    parser.add_argument('--seed',type=int,required=True)
    args=parser.parse_args()
    child(args.out,args.case,args.device,args.rep,args.maxiter,args.seed)
