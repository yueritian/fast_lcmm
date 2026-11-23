"""Advance bounded first-paper validation stages after full CUDA fits finish."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time
from run_logged_job import atomic_json,now

ROOT=Path(__file__).resolve().parents[2]

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',required=True)
    args=parser.parse_args()
    root=Path(args.out).resolve()
    input_root=Path(r'C:\chenph\python\sicdb-derived\data\research\fastlcmm_multiorgan_shock_trajectories\transfer\fastlcmm_run_package_20260702\input')
    python=sys.executable
    script=Path(__file__).parent
    progress=[]
    atomic_json(root/'pipeline_status.json',{'state':'waiting_full_cuda','started':now(),'R_execution':False})
    deadline=time.monotonic()+1800
    while True:
        report=root/'full_core4_precision_progress.json'
        full=json.loads(report.read_text()) if report.exists() else []
        if len(full)==4:
            if any(row['exit_code']!=0 for row in full): raise RuntimeError('Full CUDA series failed')
            break
        if time.monotonic()>deadline: raise TimeoutError('Full CUDA prerequisite wait expired')
        time.sleep(10)
    stages=[
        ('fixed_kernel',[python,str(script/'run_logged_job.py'),'--out',str(root),
            '--job','fixed_full_k2_kernel','--timeout','180','--',python,
            str(script/'run_saved_kernel_benchmark.py'),'--case',str(root/'sicdb/full_core4_precision_k2_cuda'),
            '--out',str(root/'kernel/full_k2'),'--repeats','20']),
        ('core2_r_like',[python,str(script/'run_sicdb_series.py'),'--out',str(root),
            '--input',str(input_root/'reference_subset_n50.csv'),'--prefix','n50_core2_r_like',
            '--rep','5','--maxiter','10','--markers','2','--start-strategies','lcmm_gridsearch_like']),
        ('core2_free',[python,str(script/'run_sicdb_series.py'),'--out',str(root),
            '--input',str(input_root/'reference_subset_n50.csv'),'--prefix','n50_core2_free',
            '--rep','5','--maxiter','10','--markers','2']),
        ('parity_final',[python,str(script/'run_cached_parity.py'),'--out',str(root),
            '--attempt','c','--cases','mult_linear_linear,mult_linear_splines']),
        ('device_pairs',[python,str(script/'run_device_comparison.py'),'--out',str(root),
            '--input',str(input_root/'reference_subset_n300.csv')]),
        ('truth_replay',[python,str(script/'run_truth_series.py'),'--out',str(root)]),
    ]
    with (root/'remaining_pipeline.log').open('x',encoding='utf-8') as stream:
        for stage,command in stages:
            status={'state':'running','stage':stage,'started':now(),'R_execution':False}
            atomic_json(root/'pipeline_status.json',status)
            print(json.dumps(status),flush=True)
            code=subprocess.run(command,cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT).returncode
            stream.flush()
            row={'stage':stage,'exit_code':code,'finished':now()}
            progress.append(row)
            atomic_json(root/'pipeline_progress.json',progress)
            # The report is a separate lightweight step; failures cannot erase fits.
            subprocess.run([python,str(script/'write_validation_report.py'),'--out',str(root)],
                cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT)
            if code:
                atomic_json(root/'pipeline_status.json',dict(row,state='failed',R_execution=False))
                return code
    atomic_json(root/'pipeline_status.json',{'state':'completed','finished':now(),'R_execution':False})
    return 0

if __name__=='__main__': raise SystemExit(main())
