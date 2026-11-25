"""One declared current-source end-to-end benchmark, with durable checkpoints."""
from pathlib import Path
import argparse,importlib,json,math,os,sys,time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from atomic_io import atomic_json
from common import sha

def clean(x):
    if isinstance(x,dict):return {str(k):clean(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)):return [clean(v) for v in x]
    if hasattr(x,"item"):
        try:x=x.item()
        except (ValueError,RuntimeError):return str(x)
    if isinstance(x,float) and not math.isfinite(x):return None
    return x

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--protocol",type=Path,required=True)
    p.add_argument("--job-id",required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    protocol=json.loads(a.protocol.read_text(encoding="utf-8"))
    task=next(x for x in protocol["tasks"] if x["id"]==a.job_id)
    case=protocol["cases"][task["case"]]
    config=protocol["configs"][task["config"]]
    assert config["software"]=="FastLCMM"
    import torch
    import pandas as pd
    import numpy as np
    import fast_lcmm
    torch.set_num_threads(config["threads"])
    torch.set_num_interop_threads(1)
    if not Path(fast_lcmm.__file__).resolve().is_relative_to(ROOT/"src"):
        raise RuntimeError("Unexpected engine import")
    for name,digest in protocol["engine_sha256"].items():
        if sha(ROOT/name)!=digest:raise RuntimeError("Engine changed: "+name)
    inp=Path(case["input"])
    if sha(inp)!=case["input_sha256"]:raise RuntimeError("Input changed")
    data=pd.read_csv(inp)
    if set(data)&{"generated_class","true_class"}:raise ValueError("Truth metadata not allowed")
    a.out.mkdir(parents=True,exist_ok=False)
    checkpoint=a.out/"checkpoints";checkpoint.mkdir()
    events=a.out/"start_events.jsonl"
    calls=0;phase="initialization";checkpoint_sec=0.
    def event(value):
        value=clean(value)
        with events.open("a",encoding="utf-8") as f:
            f.write(json.dumps(value)+"\n");f.flush();os.fsync(f.fileno())
        print(json.dumps(value),flush=True)
    def save(value,path):
        nonlocal checkpoint_sec
        started=time.perf_counter()
        temporary=path.with_suffix(path.suffix+".partial")
        with temporary.open("wb") as f:
            torch.save(value,f);f.flush();os.fsync(f.fileno())
        os.replace(temporary,path)
        checkpoint_sec+=time.perf_counter()-started
    # Wrappers observe calls and save states; no arguments, optimization results
    # or candidate-selection behavior are changed.
    def wrap(original,module_name):
        def logged(model,*args,**kwargs):
            nonlocal calls
            calls+=1;index=calls
            state=lambda:{k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
            save(dict(state_dict=state(),K=int(model.K),phase=phase,
                      input_sha256=case["input_sha256"]),
                 checkpoint/f"initial_{index:03d}.pt")
            event(dict(event="start_begin",ordinal=index,K=int(model.K),phase=phase,module=module_name))
            try:result=original(model,*args,**kwargs)
            except BaseException as e:
                save(dict(state_dict=state(),error=repr(e)),checkpoint/f"interrupted_{index:03d}.pt")
                event(dict(event="start_error",ordinal=index,error=repr(e)));raise
            save(dict(state_dict=state(),K=int(model.K),phase=phase),
                 checkpoint/f"finished_{index:03d}.pt")
            event(dict(event="start_finished",ordinal=index,phase=phase,K=int(model.K),
                       loglik=result[0],converged=bool(result[1]),iterations=result[2]))
            return result
        return logged
    for name in ["fast_lcmm._fit","fast_lcmm._lcmm","fast_lcmm._multlcmm"]:
        module=importlib.import_module(name);module._fit_one=wrap(module._fit_one,name)
    device=config["device"]
    if device=="cuda" and not torch.cuda.is_available():raise RuntimeError("CUDA required; no CPU fallback")
    atomic_json(a.out/"CONTEXT.json",dict(task=task,case=case,config=config,
        engine_sha256=protocol["engine_sha256"],imported_engine=str(fast_lcmm.__file__),
        versions=dict(python=sys.version,torch=torch.__version__,numpy=np.__version__,
                      pandas=pd.__version__,fastlcmm=fast_lcmm.__version__),
        threads=torch.get_num_threads(),interop_threads=torch.get_num_interop_threads(),
        worker_sha256=sha(Path(__file__)),input_sha256=sha(inp),truth_used=False))
    common=dict(data=data,fixed=case["fixed"],subject="ID",random="~ 1",
                device=device,dtype="float64",seed=case["fast_seed"],verbose=False)
    if case["kind"]=="single":
        fn=fast_lcmm.lcmm;common["link"]="linear"
        common["mixture"]=case["mixture"]
    else:
        fn=fast_lcmm.multlcmm
        common.update(link=["linear","linear"],start_strategies="lcmm_gridsearch_like",
                      optimizer_strategy="staged",search_branches=1)
    started=time.perf_counter()
    if device=="cuda":torch.cuda.reset_peak_memory_stats()
    init_started=time.perf_counter()
    event(dict(event="initialization_begin",seed=case["fast_seed"]))
    m1=fn(ng=1,rep=1,maxiter=100,**common)
    initialization_sec=time.perf_counter()-init_started
    save(m1,a.out/"minit.pt")
    event(dict(event="initialization_completed",conv=m1.conv,BIC=m1.BIC,seconds=initialization_sec))
    if m1.conv!=1:raise RuntimeError("Initialization not converged; state retained")
    phase="mixture";mix_started=time.perf_counter()
    final=fn(ng=2,rep=case["starts"],maxiter=10,B=m1,**common)
    search_sec=time.perf_counter()-mix_started
    save(final,a.out/"final.pt")
    final.pprob.to_csv(a.out/"postprob.csv",index=False)
    if device=="cuda":torch.cuda.synchronize()
    workflow=time.perf_counter()-started
    result=clean(dict(method=task["case"],software="FastLCMM",config=task["config"],
        K=2,N=int(data.ID.nunique()),L=len(data),M=case["M"],rep=case["starts"],
        conv=int(final.conv),npm=int(final.npm),BIC=float(final.BIC),loglik=float(final.loglik),
        workflow_sec=workflow,initialization_sec=initialization_sec,search_sec=search_sec,
        checkpoint_io_sec=checkpoint_sec,optimizer_calls=calls,
        gpu_allocated_peak_MiB=torch.cuda.max_memory_allocated()/2**20 if device=="cuda" else 0,
        seed=case["fast_seed"],input_sha256=sha(inp),final_sha256=sha(a.out/"final.pt"),
        fit_diagnostics=getattr(final,"fit_diagnostics",{}),R_used=False,
        timing="Initialization, search, per-call checkpoints, final state and posterior export; imports/input parsing excluded; CUDA setup inside timer"))
    atomic_json(a.out/"RESULT.json",result)
    print(json.dumps(result),flush=True)
    if final.conv!=1:raise RuntimeError("Final model not converged; all records retained")

if __name__=="__main__":main()
