"""Run a single SICDB case with a checkpoint after every finished start."""
from __future__ import annotations
import argparse
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).parent))
from run_logged_job import atomic_json, now
import numpy as np
import pandas as pd
import torch
from fast_lcmm import multlcmm

def clean(value):
    if isinstance(value, dict):
        return {str(k): clean(v) for k,v in value.items()}
    if isinstance(value, (tuple,list)):
        return [clean(v) for v in value]
    if isinstance(value, (float,np.floating)):
        return float(value) if math.isfinite(value) else None
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.bool_):
        return bool(value)
    return value

def atomic_torch(value, path):
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as stream:
        torch.save(value, stream)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)

def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024**2), b""):
            digest.update(block)
    return digest.hexdigest()

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--k", type=int, default=2)
    parser.add_argument("--rep", type=int, default=20)
    parser.add_argument("--maxiter", type=int, default=50)
    parser.add_argument("--minit-maxiter", type=int, default=80)
    parser.add_argument("--device", choices=["cpu","cuda"], default="cuda")
    parser.add_argument("--markers", type=int, choices=[2,4], default=4)
    parser.add_argument("--start-strategies", default=None)
    parser.add_argument("--seed", type=int, default=20260703)
    parser.add_argument("--threads", type=int, default=None)
    parser.add_argument("--minit-cache", default=None)
    parser.add_argument("--minit-only", action="store_true")
    parser.add_argument("--initial-state-dir", default=None,
        help="Replay retained initial vectors for a controlled device comparison")
    args=parser.parse_args()
    if args.threads is not None:
        if args.threads<1: raise ValueError('threads must be positive')
        torch.set_num_threads(args.threads)
    output=Path(args.out)
    output.mkdir(parents=True, exist_ok=False)
    input_path=Path(args.input)
    columns=["log_lactate","log_creatinine","neg_platelets","neg_pf_ratio"][:args.markers]
    usecols=["ID","Time",*columns]
    df=pd.read_parquet(input_path,columns=usecols) if input_path.suffix==".parquet" else pd.read_csv(input_path,usecols=usecols)
    df=df.dropna(subset=usecols).sort_values(["ID","Time"]).reset_index(drop=True)
    scale={}
    df["Time01"]=df["Time"]/72.0
    for column in columns:
        mean,sd=float(df[column].mean()),float(df[column].std(ddof=1))
        if not math.isfinite(sd) or sd<=0:
            raise ValueError("Invalid scale for "+column)
        scale[column]={"mean":mean,"sd":sd}
        df[column]=(df[column]-mean)/sd
    formula=" + ".join(columns)+" ~ Time01 + I(Time01^2)"
    counts=df.groupby("ID").size()
    manifest={"input":str(input_path),"input_sha256":sha256(input_path),
        "rows":len(df),"subjects":int(df["ID"].nunique()),
        "observations_per_subject":clean(counts.describe().to_dict()),
        "formula":formula,"markers":columns,"scale":scale,"time_divisor":72,
        "K":args.k,"rep":args.rep,"maxiter":args.maxiter,
        "minit_maxiter":args.minit_maxiter,"device":args.device,"dtype":"float64",
        "seed":args.seed,"start_strategies":args.start_strategies or "public_default",
        "R_execution":False,"started":now(),"source_file_sha256":sha256(Path(__file__)),
        "python":sys.version,"torch":torch.__version__,"cuda":torch.version.cuda,
        "torch_threads":torch.get_num_threads(),"torch_interop_threads":torch.get_num_interop_threads(),
        "engine_sha256":{str(path.relative_to(ROOT)):sha256(path)
            for path in sorted((ROOT/'src/fast_lcmm').glob('*.py'))}}
    manifest['minit_cache']=args.minit_cache
    manifest['minit_only']=args.minit_only
    manifest['initial_state_dir']=args.initial_state_dir
    atomic_json(output/"manifest.json",manifest)
    checkpoints=output/"checkpoints"
    checkpoints.mkdir()
    module=importlib.import_module("fast_lcmm._multlcmm")
    original=module._fit_one
    finished_starts=0
    phase="minit"
    def checkpointed(model,tensors,maxiter,tol,optimizer_strategy="staged"):
        nonlocal finished_starts
        ordinal=finished_starts+1
        if args.initial_state_dir and phase == 'mixture':
            frozen_path=Path(args.initial_state_dir)/f'initial_{ordinal:03d}.pt'
            frozen=torch.load(frozen_path,weights_only=False,map_location='cpu')
            if frozen['input_sha256'] != manifest['input_sha256'] or frozen['K'] != model.K:
                raise ValueError('Frozen initial vector does not match input/model')
            model.load_state_dict(frozen['state_dict'],strict=True)
        event={"event":"start_begin","phase":phase,"ordinal":ordinal,
            "timestamp":now(),"K":model.K}
        if args.initial_state_dir and phase == 'mixture':
            event['frozen_initial_sha256']=sha256(frozen_path)
        atomic_torch({'state_dict':{key:value.detach().cpu().clone()
            for key,value in model.state_dict().items()},'K':model.K,
            'phase':phase,'ordinal':ordinal,'input_sha256':manifest['input_sha256']},
            checkpoints/f'initial_{ordinal:03d}.pt')
        print(json.dumps(event),flush=True)
        result=original(model,tensors,maxiter,tol,optimizer_strategy=optimizer_strategy)
        finished_starts+=1
        ll,conv,niter,diagnostics=result
        weights={key:value.detach().cpu().clone() for key,value in model.state_dict().items()}
        atomic_torch({"state_dict":weights,"K":model.K,"p":model.p,"q":model.q,
            "phase":phase,"ordinal":ordinal,"input_sha256":manifest["input_sha256"],
            "formula":formula,"scale":scale,"time_divisor":72},checkpoints/f"start_{ordinal:03d}.pt")
        event={"event":"start_finished","phase":phase,"ordinal":ordinal,
            "timestamp":now(),"K":model.K,"loglik":ll,"converged":conv,
            "iterations":niter,"diagnostics":diagnostics}
        with (output/"start_events.jsonl").open("a",encoding="utf-8") as stream:
            stream.write(json.dumps(clean(event))+"\n")
            stream.flush()
            os.fsync(stream.fileno())
        print(json.dumps(clean(event)),flush=True)
        return result
    module._fit_one=checkpointed
    if args.device=="cuda":
        torch.cuda.reset_peak_memory_stats()
    started=time.perf_counter()
    common=dict(data=df,fixed=formula,subject="ID",random="~ 1",
        link=["linear"]*args.markers,device=args.device,dtype="float64",
        seed=args.seed,verbose=False)
    if args.minit_cache:
        cached=Path(args.minit_cache)
        cached_manifest=json.loads((cached.parent/'manifest.json').read_text())
        for key in ('input_sha256','markers','scale','formula','time_divisor','dtype'):
            if cached_manifest[key]!=manifest[key]:
                raise ValueError('Cached minit differs on '+key)
        minit=torch.load(cached,weights_only=False,map_location='cpu')
        if minit.ng!=1 or minit.conv!=1: raise ValueError('Cached minit must be converged K=1')
    else:
        minit=multlcmm(ng=1,rep=1,maxiter=args.minit_maxiter,**common)
    atomic_torch(minit,output/"minit_result.pt")
    atomic_json(output/"minit_summary.json",clean({"loglik":minit.loglik,
        "conv":minit.conv,"elapsed_sec":time.perf_counter()-started,
        "notes":minit.optimization_notes}))
    if args.minit_only:
        atomic_json(output/'summary.json',{'K':1,'loglik':minit.loglik,'conv':minit.conv,
            'elapsed_sec':time.perf_counter()-started,'R_execution':False})
        return 0
    phase="mixture"
    fit_started=time.perf_counter()
    fit=multlcmm(ng=args.k,rep=args.rep,maxiter=args.maxiter,B=minit,
        start_strategies=args.start_strategies,**common)
    if args.device=="cuda":
        torch.cuda.synchronize()
    elapsed=time.perf_counter()-started
    assigned=np.asarray(fit.assigned_class)
    result=clean({"K":args.k,"subjects":fit.n_subjects,"rows":fit.n_obs,
        "device":args.device,"dtype":"float64","rep":args.rep,"maxiter":args.maxiter,
        "seed":args.seed,"elapsed_sec":elapsed,
        "mixture_elapsed_sec":time.perf_counter()-fit_started,
        "loglik":fit.loglik,"BIC":fit.BIC,"AIC":fit.AIC,"conv":fit.conv,
        "niter":fit.niter,"npm":fit.npm,"avg_postprob":fit.avg_postprob,
        "class_counts":[int((assigned==k).sum()) for k in range(args.k)],
        "optimization_notes":fit.optimization_notes,
        "gpu_peak_allocated_bytes":torch.cuda.max_memory_allocated() if args.device=="cuda" else None,
        "gpu_peak_reserved_bytes":torch.cuda.max_memory_reserved() if args.device=="cuda" else None,
        "completed_starts":finished_starts,"R_execution":False})
    atomic_torch(fit,output/"fitted_result.pt")
    pd.DataFrame(fit.rep_diagnostics).to_csv(output/"rep_diagnostics.csv",index=False)
    atomic_json(output/"summary.json",result)
    # Patient-level artifacts remain in this ignored local validation directory.
    fit.pprob.to_parquet(output/"posteriors.parquet",index=False)
    print(json.dumps(result),flush=True)
    return 0

if __name__=="__main__":
    raise SystemExit(main())
