"""Sequential current-version timing matrix; no model implementation changes."""
from pathlib import Path
import argparse,csv,decimal,hashlib,json,math,os,shutil,subprocess,sys,time
from common import ARCHIVE, HIST
ROOT=Path(__file__).resolve().parents[1]
from atomic_io import atomic_json
from common import sha,job,load
from release_source import verify_source

CONFIGS={
 "fast_cpu1":dict(software="FastLCMM",device="cpu",threads=1,min_available_GiB=2.75),
 "r_serial":dict(software="R",mode="model",workers=1,threads=1,min_available_GiB=3.25),
 "fast_cpu8":dict(software="FastLCMM",device="cpu",threads=8,min_available_GiB=2.75),
 "r_cl8":dict(software="R",mode="starts",workers=8,threads=1,min_available_GiB=3.5),
 "fast_gpu":dict(software="FastLCMM",device="cuda",threads=1,min_available_GiB=3.25),
}

def matrix(cases=None):
    configs=list(CONFIGS);cases=list(cases) if cases is not None else ["lcmm_linear","mult_linear_linear","sicdb_core2"]
    result=[]
    for repeat in range(3):
        co=cases[repeat:]+cases[:repeat]
        start=(2*repeat)%5
        order=configs[start:]+configs[:start]
        for case in co:
            for config in order:
                result.append(dict(id=f"r{repeat+1}_{case}_{config}",
                                   repeat=repeat+1,case=case,config=config))
    return result

def prepare(out,rscript,public_root=None,sicdb_input=None,sicdb_reference=None):
    import pandas as pd
    out.mkdir(parents=True,exist_ok=False)
    inp=out/"inputs";inp.mkdir()
    if public_root is None:
        from run_public import generate
        source=out/"generated_public";source.mkdir()
        generate(source)
    else:
        source=Path(public_root).resolve()
    declared=[
      ("lcmm_linear",source/"n500_lcmm_linear/input.csv",["ID","Time","Y"],
       "Y ~ Time + I(Time^2)","~ Time + I(Time^2)",1,500,11752,50,13,20260719,"single","R_n500_lcmm_linear"),
      ("mult_linear_linear",source/"n500_mult_linear_linear/input.csv",["ID","Time","Y_cont1","Y_cont2"],
       "Y_cont1 + Y_cont2 ~ Time + I(Time^2)","~ Time + I(Time^2)",2,500,11766,50,13,20260613,"multi","R_n500_mult_linear_linear")]
    if sicdb_input is not None:
        if sicdb_reference is None:
            raise ValueError('SICdb comparison requires a local authorized --sicdb-reference posterior CSV')
        declared.append(("sicdb_core2",Path(sicdb_input).resolve(),
       ["ID","Time","log_lactate","log_creatinine"],
       "log_lactate + log_creatinine ~ Time01 + I(Time01^2)","~ Time01 + I(Time01^2)",
       2,50,1872,5,20260703,20260703,"multi","R_sicdb_n50_core2"))
    cases={}
    refs=ARCHIVE/"paper/tables/validation_20261013/historical_table9_contemporaneous_R.csv"
    with refs.open(encoding="utf-8-sig",newline="") as f:reference={x["task"]:x for x in csv.DictReader(f)}
    for name,path,columns,fixed,mixture,m,n,l,starts,fs,rs,kind,r_name in declared:
        data=pd.read_csv(path,usecols=columns).dropna(subset=columns).sort_values(["ID","Time"]).reset_index(drop=True)
        if len(data)!=l or data.ID.nunique()!=n:raise ValueError("Declared input shape differs")
        scaling={}
        if name=="sicdb_core2":
            contract=load(ARCHIVE/"contracts/subset50.json")
            data["Time01"]=data.Time/72.
            for marker in ["log_lactate","log_creatinine"]:
                mean=float(data[marker].mean());sd=float(data[marker].std(ddof=1))
                if abs(mean-contract["scale"][marker]["mean"])>1e-12 or abs(sd-contract["scale"][marker]["sd"])>1e-12:
                    raise ValueError("SICdb scale differs from declared input")
                data[marker]=(data[marker]-mean)/sd;scaling[marker]=dict(mean=mean,sd=sd)
        target=inp/(name+".csv")
        data.to_csv(target,index=False,float_format="%.17g")
        cases[name]=dict(input=str(target),input_sha256=sha(target),source=str(path),
            source_sha256=sha(path),N=n,L=l,M=m,K=2,starts=starts,fixed=fixed,mixture=mixture,
            kind=kind,fast_seed=fs,r_seed=rs,scaling=scaling,
            reference_BIC=float(reference[r_name]["R_BIC"]),
            reference_postprob=str(Path(sicdb_reference).resolve() if name=="sicdb_core2" else
                HIST/f"public_synthetic/n500_{name}/{name}_r_postprob.csv"),
            restricted=name=="sicdb_core2")
        if not Path(cases[name]["reference_postprob"]).is_file():raise FileNotFoundError(cases[name]["reference_postprob"])
    release=verify_source(ROOT)
    engine=release['engine_sha256']
    helpers=[Path(__file__),ROOT/"replication/current_timing_worker.py",ROOT/"replication/current_timing_reference.R",
             ROOT/"replication/logged_job.py",ROOT/"replication/atomic_io.py",
             ROOT/"replication/common.py",ROOT/"replication/release_source.py"]
    tasks=matrix(cases)
    from datetime import date
    protocol=dict(date=date.today().isoformat(),version=release['version'],cases=cases,configs=CONFIGS,tasks=tasks,
        engine_sha256=engine,helper_sha256={str(x):sha(x) for x in helpers},rscript=str(rscript),
        seeds="Same declared case-specific seed repeated to measure timing variation; R and Fast RNGs are not asserted identical.",
        budgets=dict(Fast_K1=dict(rep=1,maxiter=100),Fast_K2=dict(maxiter=10),
                     R_K1=100,R_pilot=10,R_final=100),
        threads="OMP/MKL/OpenBLAS set to declared threads before launch; R workers one thread each; Fast interop=1",
        repeats=3,order="Case order and five-configuration order rotate between repetitions",
        timing="Complete initialization-to-result workflow with per-call checkpoints and final posterior export; imports/input parsing excluded; R cluster startup included/shutdown excluded; Fast CUDA setup inside timer",
        total_runs=len(tasks),R_runs=sum(CONFIGS[t['config']]['software']=='R' for t in tasks),
        Fast_runs=sum(CONFIGS[t['config']]['software']=='FastLCMM' for t in tasks),
        controls=dict(timeout_sec=3600,max_process_tree_RSS_GiB=3.,stop_free_RAM_GiB=1.),
        hardware=dict(cpu="Intel Core i7-14650HX",cores=16,logical_threads=24,
                      gpu="NVIDIA GeForce RTX 5060 Laptop GPU"),
        no_cached_K1=True,no_model_source_changes=True,no_minute_data=True)
    atomic_json(out/"PROTOCOL.json",protocol)
    atomic_json(out/"PROGRESS.json",dict(state="prepared",completed=0,total=len(tasks)))
    (out/"README.md").write_text("Current-version same-machine timing. Restricted SICdb inputs/states remain local. Each result, checkpoint, process log and resource sample is retained. PROTOCOL.json is immutable for this matrix. STOP after round 1 for review before repeating.\n",encoding="utf-8")
    print(json.dumps(dict(state="prepared",out=str(out),tasks=len(tasks),model_runs_launched=0)),flush=True)

def labels(path):
    with Path(path).open(encoding="utf-8-sig",newline="") as f:
        data=list(csv.DictReader(f))
    result={}
    for row in data:
        key=next(row[x] for x in ["subject_id","ID"] if x in row)
        key=str(decimal.Decimal(key).normalize())
        if key in result:raise ValueError("Duplicate subject")
        result[key]=int(float(row["class"]))
    return result

def ari(left,right):
    if set(left)!=set(right):raise ValueError("Subject IDs differ")
    from collections import Counter
    n=len(left);c=Counter((left[k],right[k]) for k in left);a=Counter(left.values());b=Counter(right.values())
    comb=lambda x:x*(x-1)/2
    ab=sum(comb(v) for v in c.values());aa=sum(comb(v) for v in a.values());bb=sum(comb(v) for v in b.values())
    expect=aa*bb/comb(n);denom=(aa+bb)/2-expect
    return (ab-expect)/denom if denom else 1.

def evaluate(protocol,task,native):
    config=protocol["configs"][task["config"]];case=protocol["cases"][task["case"]]
    if config["software"]=="R":
        with (native/"RESULT.csv").open(encoding="utf-8-sig",newline="") as f:res=next(csv.DictReader(f))
    else:res=load(native/"RESULT.json")
    if int(float(res["conv"]))!=1 or not math.isfinite(float(res["BIC"])):
        raise RuntimeError("Non-converged/non-finite final result retained for review")
    if int(float(res["N"]))!=case["N"] or int(float(res["L"]))!=case["L"]:
        raise RuntimeError("Result input dimensions differ")
    score=ari(labels(native/"postprob.csv"),labels(case["reference_postprob"]))
    row=dict(id=task["id"],repeat=task["repeat"],case=task["case"],config=task["config"],
        software=config["software"],N=case["N"],L=case["L"],M=case["M"],K=2,
        starts=case["starts"],workflow_sec=float(res["workflow_sec"]),
        initialization_sec=float(res["initialization_sec"]),BIC=float(res["BIC"]),
        loglik=float(res["loglik"]),conv=1,npm=int(float(res["npm"])),
        BIC_minus_old_R_reference=float(res["BIC"])-case["reference_BIC"],
        ARI_vs_reference=score,input_sha256=case["input_sha256"],
        result_sha256=sha(native/("RESULT.csv" if config["software"]=="R" else "RESULT.json")),
        reference_only_for_postfit_check=True)
    return row

def run(out,max_round):
    import psutil
    protocol=load(out/"PROTOCOL.json")
    total=len(protocol['tasks'])
    for path,digest in protocol["helper_sha256"].items():
        if sha(Path(path))!=digest:raise RuntimeError("Benchmark helper changed; do not silently resume")
    for path,digest in protocol["engine_sha256"].items():
        if sha(ROOT/path)!=digest:raise RuntimeError("Engine changed")
    accepted=[]
    for task in protocol["tasks"]:
        if task["repeat"]>max_round:break
        case=protocol["cases"][task["case"]];config=protocol["configs"][task["config"]]
        folder=out/"runs"/task["id"];native=folder/"native"
        if (folder/"ACCEPTED.json").exists():
            old=load(folder/"ACCEPTED.json")
            if old["input_sha256"]!=sha(Path(case["input"])):raise RuntimeError("Accepted input changed")
            observed=evaluate(protocol,task,native)
            if observed["result_sha256"]!=old["result_sha256"]:raise RuntimeError("Accepted result changed")
            accepted.append(old);continue
        if folder.exists():raise RuntimeError("Unaccepted attempt retained; inspect before any retry: "+str(folder))
        # Record a pause before starting, with no child process or lost results.
        available=psutil.virtual_memory().available/2**30
        if available<config["min_available_GiB"]:
            atomic_json(out/"PROGRESS.json",dict(state="resource_paused",completed=len(accepted),total=total,
                next=task["id"],available_GiB=available,required_GiB=config["min_available_GiB"]))
            print(json.dumps(dict(state="resource_paused",next=task["id"],available_GiB=available,
                                  required_GiB=config["min_available_GiB"])),flush=True)
            return
        folder.mkdir(parents=True,exist_ok=False)
        env_threads=str(config["threads"])
        for key in ["OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS",
                    "VECLIB_MAXIMUM_THREADS","BLIS_NUM_THREADS"]:os.environ[key]=env_threads
        os.environ["LC_ALL"]="C";os.environ["LANG"]="C";os.environ["PYTHONDONTWRITEBYTECODE"]="1"
        os.environ["CUDA_VISIBLE_DEVICES"]="0" if config.get("device")=="cuda" else "-1"
        if config["software"]=="R":
            command=[protocol["rscript"],"--vanilla",ROOT/"replication/current_timing_reference.R",
                     case["input"],native,task["case"],config["mode"],config["workers"],case["starts"],case["r_seed"]]
        else:
            os.environ["CUDA_VISIBLE_DEVICES"]="0" if config["device"]=="cuda" else "-1"
            command=[sys.executable,"-u",ROOT/"replication/current_timing_worker.py","--protocol",out/"PROTOCOL.json",
                     "--job-id",task["id"],"--out",native]
        atomic_json(out/"PROGRESS.json",dict(state="running",completed=len(accepted),total=total,
                    current=task["id"],pid=os.getpid(),round=task["repeat"]))
        print(json.dumps(dict(event="begin",id=task["id"],completed=len(accepted),total=total)),flush=True)
        try:
            state=job(folder,"process",command,timeout=3600,max_rss=3.,allow_r=config["software"]=="R",
                      min_available_gib=config["min_available_GiB"])
            row=evaluate(protocol,task,native);row["process_wall_sec"]=state["elapsed_sec"]
            row["process_tree_peak_RSS_GiB"]=state["peak_rss_bytes"]/2**30
            row["protocol_sha256"]=sha(out/"PROTOCOL.json")
            atomic_json(folder/"ACCEPTED.json",row);accepted.append(row)
            atomic_json(out/"ACCEPTED_PROGRESS.json",dict(completed=len(accepted),results=accepted))
            with (out/f"SUMMARY_{len(accepted):02d}.csv").open("x",encoding="utf-8",newline="") as f:
                writer=csv.DictWriter(f,fieldnames=list(row));writer.writeheader();writer.writerows(accepted)
                f.flush();os.fsync(f.fileno())
            print(json.dumps(dict(event="accepted",id=task["id"],seconds=row["workflow_sec"],
                       BIC=row["BIC"],ARI=row["ARI_vs_reference"],completed=len(accepted))),flush=True)
            if row["ARI_vs_reference"]<1 or abs(row["BIC_minus_old_R_reference"])>.001:
                atomic_json(out/"PROGRESS.json",dict(state="endpoint_review_needed",completed=len(accepted),last=task["id"]))
                return
        except BaseException as e:
            atomic_json(out/"PROGRESS.json",dict(state="stopped",completed=len(accepted),failed=task["id"],error=repr(e)))
            raise
    atomic_json(out/"PROGRESS.json",dict(state="round1_complete" if max_round==1 else "completed",
                completed=len(accepted),total=total,results=accepted))
    print(json.dumps(dict(state="round1_complete" if max_round==1 else "completed",completed=len(accepted))),flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--out",type=Path,required=True)
    p.add_argument("--prepare",action="store_true");p.add_argument("--run",action="store_true")
    p.add_argument("--max-round",type=int,choices=[1,3],default=1)
    p.add_argument("--rscript",default=shutil.which('Rscript') or 'Rscript')
    p.add_argument("--public-input-root",type=Path,help="Optional previously generated public input directories")
    p.add_argument("--sicdb-input",type=Path,help="Authorized raw-rebuilt N=50 subset; absent by default")
    p.add_argument("--sicdb-reference",type=Path,help="Authorized local posterior reference, not distributed")
    p.add_argument("--authorized-sicdb",action='store_true')
    a=p.parse_args();out=a.out.resolve()
    if a.sicdb_input and not a.authorized_sicdb:p.error('--sicdb-input requires --authorized-sicdb')
    if a.prepare:prepare(out,a.rscript,a.public_input_root,a.sicdb_input,a.sicdb_reference)
    if a.run:run(out,a.max_round)
    if not (a.prepare or a.run):p.error("Choose --prepare or --run")

if __name__=="__main__":main()
