"""Use an unchanged frozen simulation driver, then prepare its independent audit."""
from pathlib import Path
import argparse
import hashlib
import json
import runpy
import shutil
import sys

def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
    p=argparse.ArgumentParser();p.add_argument('--input',required=True);p.add_argument('--input-sha256',required=True)
    p.add_argument('--out',required=True);p.add_argument('--source-root',required=True);p.add_argument('--k',type=int,required=True);p.add_argument('--seed',type=int,required=True)
    a=p.parse_args();root=Path(a.source_root).resolve();out=Path(a.out).resolve();inp=Path(a.input).resolve()
    if digest(inp)!=a.input_sha256:raise ValueError('Simulation input checksum differs')
    sys.path.insert(0,str(root/'src'))
    import torch
    if not torch.cuda.is_available():raise RuntimeError('Exact frozen simulation protocol requires CUDA; use demo for CPU operation')
    driver=root/'validation/benchmarks/simulation_truth_recovery/scripts/fit_truth_recovery.py'
    sys.argv=[str(driver),'--input',str(inp),'--out',str(out),'--markers','4','--k-values',str(a.k),
              '--rep','10','--maxiter','20','--minit-maxiter','30','--device','cuda','--dtype','float64',
              '--seed',str(a.seed),'--gh-nodes','10','--start-strategies','random_minit','--durable-checkpoints']
    try:runpy.run_path(str(driver),run_name='__main__')
    except SystemExit as e:
        if e.code not in (None,0):raise
    result_path=out/f'K{a.k}_fitted_result.pt';fit=torch.load(result_path,map_location='cpu',weights_only=False)
    shutil.copy2(result_path,out/'fitted_result.pt');fit.pprob.to_csv(out/'postprob.csv',index=False)
    markers=['Y1','Y2','Y3','Y4']
    manifest=dict(input=str(inp),input_sha256=a.input_sha256,formula='Y1 + Y2 + Y3 + Y4 ~ Time + I(Time^2)',markers=markers,
                  scale={m:dict(mean=0.0,sd=1.0) for m in markers},time_divisor=1.0)
    import csv
    with (out/'truth_recovery_summary.csv').open(encoding='utf-8-sig') as f:row=next(csv.DictReader(f))
    import pandas as pd
    generated_k=int(pd.read_csv(inp,usecols=['generated_class'])['generated_class'].nunique())
    records={'PREPROCESSING_MANIFEST.json':manifest,'CONTEXT.json':dict(
        engine_sha256={p.relative_to(root).as_posix():digest(p) for p in sorted((root/'src/fast_lcmm').glob('*.py'))},
        original_driver_sha256=digest(driver),truth_removed_by_unchanged_driver=True),
        'RESULT.json':dict(K=a.k,conv=fit.conv,BIC=fit.BIC,loglik=fit.loglik,fit_elapsed_sec=float(row['elapsed_sec']),
                           generated_K=generated_k,truth_ARI=float(row['truth_ari']),truth_used_for_fit=False)}
    for name,record in records.items():(out/name).write_text(json.dumps(record,indent=2),encoding='utf-8')
if __name__=='__main__':main()
