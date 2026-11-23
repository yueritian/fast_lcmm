"""Replay the retained nine simulation datasets without exposing truth to fitting."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import pandas as pd
from run_logged_job import atomic_json

ROOT=Path(__file__).resolve().parents[2]

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',required=True)
    parser.add_argument('--datasets',default='')
    parser.add_argument('--device',choices=['cpu','cuda'],default='cuda')
    args=parser.parse_args()
    root=Path(args.out).resolve()
    historical=pd.read_csv(ROOT/'validation/reports/simulation_truth_recovery/clean_n300_core4_multiseed_summary.csv')
    selected=set(args.datasets.split(',')) if args.datasets else None
    progress=[]
    label='truth' if args.device=='cuda' else 'truth_cpu'
    with (root/(label+'_controller.log')).open('x',encoding='utf-8') as stream:
        for dataset,group in historical.groupby('dataset',sort=False):
            if selected and dataset not in selected: continue
            input_path=ROOT/'validation/data/generated/simulation_truth_recovery'/(dataset+'.csv')
            output=root/label/dataset
            output.mkdir(parents=True,exist_ok=False)
            atomic_json(output/'input_manifest.json',{'input':str(input_path),
                'sha256':hashlib.sha256(input_path.read_bytes()).hexdigest(),
                'truth_K':int(group.iloc[0]['true_K']),'seed':int(group.iloc[0]['seed']),
                'truth_removed_before_fit':True,'R_execution':False,
                'device':args.device,
                'candidate_K':group['fit_K'].astype(int).tolist()})
            command=[sys.executable,str(ROOT/'validation/paper1/run_logged_job.py'),
                '--out',str(root),'--job',label+'_'+dataset,'--timeout','1200','--',sys.executable,
                str(ROOT/'validation/benchmarks/simulation_truth_recovery/scripts/fit_truth_recovery.py'),
                '--input',str(input_path),'--out',str(output),'--rep','10','--maxiter','20',
                '--minit-maxiter','30','--device',args.device,'--dtype','float64',
                '--seed',str(int(group.iloc[0]['seed'])),'--start-strategies','random_minit',
                '--k-values',','.join(str(int(k)) for k in group['fit_K']),
                '--durable-checkpoints']
            code=subprocess.run(command,stdout=stream,stderr=subprocess.STDOUT).returncode
            stream.flush()
            result=pd.read_csv(output/'truth_recovery_summary.csv') if (output/'truth_recovery_summary.csv').exists() else None
            record={'dataset':dataset,'device':args.device,'exit_code':code,'candidate_count':0 if result is None else len(result)}
            if result is not None:
                best=result.loc[result['BIC'].idxmin()]
                record.update(selected_K=int(best['K']),true_K=int(group.iloc[0]['true_K']),
                    selected_conv=int(best['conv']),selected_ARI=float(best['truth_ari']),
                    total_mixture_sec=float(result['elapsed_sec'].sum()))
            progress.append(record)
            atomic_json(root/(label+'_progress.json'),progress)
            print(json.dumps(record),flush=True)
            if code: return code
    return 0

if __name__=='__main__': raise SystemExit(main())
