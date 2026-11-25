"""Audit complete timing runs and direct current R/Fast agreement; never fit."""
from pathlib import Path
import argparse,csv,hashlib,json,math
from atomic_io import atomic_json
from run_current_timing import ari,labels

def sha(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda:f.read(1024**2),b""):h.update(block)
    return h.hexdigest()

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--partial",action="store_true")
    a=p.parse_args();out=a.out.resolve();root=Path(__file__).resolve().parents[1]
    protocol=json.loads((out/"PROTOCOL.json").read_text(encoding="utf-8"))
    digest=sha(out/"PROTOCOL.json");checked=[];missing=[];checks=[]
    def check(name,value):
        checks.append(dict(name=name,pass_=bool(value)))
        if not value:raise AssertionError(name)
    for rel,h in protocol["engine_sha256"].items():check("engine "+rel,sha(root/rel)==h)
    for name,h in protocol["helper_sha256"].items():check("helper "+Path(name).name,sha(Path(name))==h)
    expected=len(protocol['cases'])*len(protocol['configs'])*protocol['repeats']
    check("unique declared task identities",len(protocol["tasks"])==len({x["id"] for x in protocol["tasks"]})==expected)
    for task in protocol["tasks"]:
        folder=out/"runs"/task["id"];native=folder/"native"
        if not (folder/"ACCEPTED.json").exists():missing.append(task["id"]);continue
        accepted=json.loads((folder/"ACCEPTED.json").read_text(encoding="utf-8"))
        config=protocol["configs"][task["config"]];case=protocol["cases"][task["case"]]
        check(task["id"]+" protocol",accepted["protocol_sha256"]==digest)
        check(task["id"]+" input",sha(Path(case["input"]))==accepted["input_sha256"]==case["input_sha256"])
        with Path(case["input"]).open(encoding="utf-8-sig",newline="") as f:
            columns=next(csv.reader(f))
        check(task["id"]+" no fitting truth labels",not set(columns)&{"generated_class","true_class"})
        status=json.loads((folder/"jobs/process/final_status.json").read_text(encoding="utf-8"))
        check(task["id"]+" completed process",status["state"]=="completed" and status["exit_code"]==0 and status["stop_reason"] is None)
        check(task["id"]+" final convergence",accepted["conv"]==1)
        if config["software"]=="R":
            path=native/"RESULT.csv"
            with path.open(encoding="utf-8-sig",newline="") as f:r=next(csv.DictReader(f))
            check(task["id"]+" exact starts",int(r["completed_pilots"])==int(r["rep"])==case["starts"])
            check(task["id"]+" model workers",int(r["nproc"])==1 and int(r["workers"])==config["workers"])
            check(task["id"]+" parent math threads",r["OMP_THREADS"]==r["MKL_THREADS"]=="1")
            check(task["id"]+" seed",int(r["seed"])==case["r_seed"])
            check(task["id"]+" R models retained",(native/"minit.rds").is_file() and (native/"final.rds").is_file())
            expected=case["starts"]+1
            check(task["id"]+" all R call records",len(list(native.glob("call_*.csv")))==expected)
            check(task["id"]+" all R initial states",len(list(native.glob("initial_*.rds")))==expected)
            check(task["id"]+" all R fitted states",len(list(native.glob("fit_*.rds")))==expected)
            if config["workers"]==8:check(task["id"]+" worker environment retained",(native/"worker_environment.rds").is_file())
        else:
            path=native/"RESULT.json";r=json.loads(path.read_text(encoding="utf-8"))
            context=json.loads((native/"CONTEXT.json").read_text(encoding="utf-8"))
            check(task["id"]+" source",context["engine_sha256"]==protocol["engine_sha256"])
            check(task["id"]+" import",Path(context["imported_engine"]).is_relative_to(root/"src"))
            check(task["id"]+" threads",context["threads"]==config["threads"] and context["interop_threads"]==1)
            check(task["id"]+" seed",int(r["seed"])==case["fast_seed"])
            check(task["id"]+" starts",int(r["rep"])==case["starts"])
            diagnostics=r["fit_diagnostics"]
            score=diagnostics["max_abs_score"];tol=diagnostics["score_tol"]
            check(task["id"]+" finite raw score",math.isfinite(score) and score<=tol and diagnostics["raw_score_satisfied"])
            check(task["id"]+" no numerical guard",not diagnostics["numerical_guard_active"])
            check(task["id"]+" class support",sum(diagnostics["hard_class_counts"])==case["N"] and diagnostics["class_support_satisfied"])
            if case["kind"]=="multi":
                mode=diagnostics["mode_search"]
                check(task["id"]+" actual requested starts",mode["optimized_start_count"]==case["starts"])
                check(task["id"]+" no cached anchor",not mode["cached_anchor"]["enabled"])
            check(task["id"]+" final state digest",sha(native/"final.pt")==r["final_sha256"])
            check(task["id"]+" minit retained",(native/"minit.pt").is_file())
            calls=r["optimizer_calls"]
            check(task["id"]+" all Fast initial states",len(list((native/"checkpoints").glob("initial_*.pt")))==calls)
            check(task["id"]+" all Fast fitted states",len(list((native/"checkpoints").glob("finished_*.pt")))==calls)
        check(task["id"]+" numeric result retained",sha(path)==accepted["result_sha256"])
        check(task["id"]+" BIC record",float(r["BIC"])==accepted["BIC"])
        posterior=native/"postprob.csv";values=labels(posterior)
        check(task["id"]+" posterior subjects",len(values)==case["N"])
        accepted["new_posterior_sha256"]=sha(posterior)
        checked.append((accepted,values))
    if missing and not a.partial:raise RuntimeError(f"{len(missing)} missing declared runs")
    pairwise=[]
    for case in protocol["cases"]:
        rr=[x for x in checked if x[0]["case"]==case and x[0]["software"]=="R"]
        ff=[x for x in checked if x[0]["case"]==case and x[0]["software"]=="FastLCMM"]
        for left in rr:
            for right in ff:
                pairwise.append(dict(case=case,R_id=left[0]["id"],Fast_id=right[0]["id"],
                    absolute_BIC_difference=abs(left[0]["BIC"]-right[0]["BIC"]),
                    ARI=ari(left[1],right[1]),npm_equal=left[0]["npm"]==right[0]["npm"]))
    check("direct current endpoint agreement",all(x["ARI"]==1 and x["absolute_BIC_difference"]<.001 and x["npm_equal"] for x in pairwise))
    if not missing:
        check("declared R and Fast workflows",sum(x[0]["software"]=="R" for x in checked)==protocol['R_runs'] and sum(x[0]["software"]=="FastLCMM" for x in checked)==protocol['Fast_runs'])
        expected_pairs=sum(
            sum(x['case']==case and protocol['configs'][x['config']]['software']=='R' for x in protocol['tasks'])*
            sum(x['case']==case and protocol['configs'][x['config']]['software']=='FastLCMM' for x in protocol['tasks'])
            for case in protocol['cases'])
        check("all declared direct comparisons",len(pairwise)==expected_pairs)
        for case in protocol["cases"]:
            for config in protocol["configs"]:
                repeats=[x[0]["repeat"] for x in checked if x[0]["case"]==case and x[0]["config"]==config]
                check(case+" "+config+" has all repeats",sorted(repeats)==[1,2,3])
    report=dict(state="partial" if missing else "completed",all_observed_checks_pass=True,
        completed=len(checked),declared=expected,missing=missing,checks=checks,
        direct_current_comparisons=pairwise,
        min_current_ARI=min((x["ARI"] for x in pairwise),default=None),
        max_current_BIC_difference=max((x["absolute_BIC_difference"] for x in pairwise),default=None),
        protocol_sha256=digest,model_fits_performed_by_audit=0,R_fits_performed_by_audit=0,
        patient_records_exported=False)
    atomic_json(out/("PARTIAL_AUDIT.json" if missing else "FINAL_AUDIT.json"),report)
    print(json.dumps({k:v for k,v in report.items() if k not in {"checks","direct_current_comparisons","missing"}},ensure_ascii=False))

if __name__=="__main__":main()
