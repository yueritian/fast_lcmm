"""One isolated process per model; select current or explicitly archived engine."""
import argparse
import csv
import importlib.util
import json
import os
from pathlib import Path
import runpy
import sys
import time
from common import ARCHIVE, HIST, ROOT, load, sha, write, versions

def module(path, name):
    spec = importlib.util.spec_from_file_location(name,path)
    obj = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(obj)
    return obj

def main():
    p = argparse.ArgumentParser()
    p.add_argument('mode',choices=['parity','simulation'])
    p.add_argument('--case',required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--input',type=Path)
    p.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    p.add_argument('--engine',choices=['current','archived'],default='current')
    p.add_argument('--k',type=int)
    p.add_argument('--with-r',action='store_true')
    p.add_argument('--rscript',default='Rscript')
    a = p.parse_args()
    started=time.perf_counter()
    plan=load(HIST/'REPLICATION_PLAN.json')
    if a.mode=='parity':
        item=next(x for x in plan['public_cases'] if x['name']==a.case)
        source=HIST/'source_snapshots'/item['source_snapshot']
    else:
        item=next(x for x in plan['truth_cases'] if x['name']==a.case)
        source=ARCHIVE/'source_snapshots/matrix_20261012'
        a.out.mkdir(parents=True,exist_ok=False)
    if a.engine == 'current':
        source = ROOT
    sys.path.insert(0,str(source/'src'))
    sys.path.insert(1,str(HIST/'validation'))
    import torch
    torch.set_num_threads(1)
    import fast_lcmm
    if not Path(fast_lcmm.__file__).resolve().is_relative_to(source.resolve()):
        raise RuntimeError('Unexpected engine import')
    inp=a.out/'input.csv' if a.mode=='parity' else a.input
    context=dict(input_sha256=sha(inp),seed=item['seed'],source=str(source),
        engine_selection=a.engine, imported_engine_file=str(Path(fast_lcmm.__file__).resolve()),
        orchestration_worker_sha256=sha(Path(__file__)),
        source_sha256={p.relative_to(source).as_posix():sha(p) for p in (source/'src/fast_lcmm').glob('*.py')},
        software_versions=versions(),engine_version=fast_lcmm.__version__,device=a.device,
        CUDA_VISIBLE_DEVICES=os.environ.get('CUDA_VISIBLE_DEVICES'),
        threads=1,truth_used_for_fitting=False)
    write(a.out/'NEW_RUN_CONTEXT.json',context)
    if a.mode=='parity':
        if a.with_r:
            import subprocess
            script=HIST/'validation/benchmarks'/item['suite']/'reference.R'
            cmd=[a.rscript,'--vanilla',str(script),str(inp),str(a.out),str(item['rep']),str(item['maxiter']),item['method'],'1','2']
            if item['suite']=='synthetic_method_suite':
                cmd.append('100')
            subprocess.run(cmd,check=True)
        worker=module(HIST/'replication_case_worker.py','archived_case_worker')
        worker.ROOT=HIST
        worker.child(str(a.out),item['method'],a.device,item['rep'],item['maxiter'],item['seed'])
        acceptance=module(HIST/'replication_acceptance.py','archived_acceptance')
        expectations=load(HIST/'EXPECTED_RESULTS.json')['public']
        if a.with_r:
            write(a.out/'R_RECOMPUTED.json',{'new_R':True})
        result=acceptance.compare_public(item,a.out,expectations[a.case])
        result.update(case=a.case,pass_=result['status']=='pass')
        result['pass']=result.pop('pass_')
    else:
        # Keep the experimental protocol frozen while selecting the model engine.
        driver=ARCHIVE/'source_snapshots/matrix_20261012/validation/benchmarks/simulation_truth_recovery/scripts/fit_truth_recovery.py'
        write(a.out/'DRIVER_SOURCE.json',dict(path=str(driver),sha256=sha(driver)))
        sys.argv=[str(driver),'--input',str(inp),'--out',str(a.out),'--markers','4','--k-values',str(a.k),
            '--rep','10','--maxiter','20','--minit-maxiter','30','--device',a.device,'--dtype','float64',
            '--seed',str(item['seed']),'--gh-nodes','10','--start-strategies','random_minit','--durable-checkpoints']
        try:
            runpy.run_path(str(driver),run_name='__main__')
        except SystemExit as exc:
            if exc.code not in (0,None):
                raise
        import pandas as pd
        row=pd.read_csv(a.out/'truth_recovery_summary.csv').iloc[0]
        expected=next(r for r in load(ARCHIVE/'REPLICATION_PLAN.json')['cases']
            if r['mode']=='simulation' and 'truth_'+r['group']==a.case and r['K']==a.k)['expected']['BIC']
        # An independent CPU likelihood/information audit is performed by the existing verifier.
        fit=torch.load(a.out/f'K{a.k}_fitted_result.pt',map_location='cpu',weights_only=False)
        torch.save(fit,a.out/'fitted_result.pt')
        fit.pprob.to_csv(a.out/'postprob.csv',index=False)
        markers=['Y1','Y2','Y3','Y4']
        manifest=dict(input=str(inp.resolve()),input_sha256=sha(inp),formula='Y1 + Y2 + Y3 + Y4 ~ Time + I(Time^2)',
            markers=markers,scale={m:dict(mean=0.0,sd=1.0) for m in markers},time_divisor=1.0)
        write(a.out/'PREPROCESSING_MANIFEST.json',manifest)
        write(a.out/'CONTEXT.json',dict(manifest=manifest,engine_sha256=context['source_sha256']))
        import subprocess
        subprocess.run([sys.executable,str(ARCHIVE/'validation/paper1/verify_search_portfolio_case.py'),
            '--case',str(a.out),'--manifest',str(a.out/'PREPROCESSING_MANIFEST.json'),
            '--source-root',str(source)],check=True)
        audit=load(a.out/'VERIFIED.json')
        result=dict(case=a.case,K=a.k,BIC=float(row.BIC),expected_BIC=expected,ARI=float(row.truth_ari),
            conv=int(row['conv']),audit_pass=audit['audit_pass'],score=audit['max_abs_original_total_score'])
        result['pass']=result['conv']==1 and abs(result['BIC']-expected)<=.001 and audit['audit_pass'] is True
    imports={name:str(Path(mod.__file__).resolve()) for name,mod in sys.modules.items()
             if (name=='fast_lcmm' or name.startswith('fast_lcmm.')) and getattr(mod,'__file__',None)}
    write(a.out/'ENGINE_IMPORTS.json',dict(source=str(source),modules=imports))
    if any(not Path(path).is_relative_to((source/'src/fast_lcmm').resolve()) for path in imports.values()):
        raise RuntimeError('Mixed model source detected; inspect ENGINE_IMPORTS.json')
    result.update(actual_elapsed_sec=time.perf_counter()-started,**context)
    write(a.out/'ACCEPTANCE.json',result)
    print(json.dumps(result,ensure_ascii=False),flush=True)
    if not result['pass']:
        raise SystemExit(2)

if __name__=='__main__':
    main()
