"""Run sequential CPU/CUDA pairs with the same input, seed and search budget."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import torch
import pandas as pd
from run_logged_job import atomic_json

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',required=True)
    parser.add_argument('--input',required=True)
    parser.add_argument('--prefix',default='device_n300')
    parser.add_argument('--rep',type=int,default=5)
    parser.add_argument('--repeats',type=int,default=3)
    parser.add_argument('--timeout',type=int,default=600)
    parser.add_argument('--resume',action='store_true')
    parser.add_argument('--frozen-start-prefix',default=None)
    args=parser.parse_args()
    root=Path(args.out).resolve()
    threads=torch.get_num_threads()
    progress_path=root/(args.prefix+'_progress.json')
    records=json.loads(progress_path.read_text()) if args.resume and progress_path.exists() else []
    with (root/(args.prefix+'_controller.log')).open('a' if args.resume else 'x',encoding='utf-8') as stream:
        minit_output=root/'sicdb'/(args.prefix+'_shared_minit')
        preparation=[sys.executable,str(Path(__file__).with_name('run_logged_job.py')),
            '--out',str(root),'--job',args.prefix+'_prepare_minit','--timeout','180','--',sys.executable,
            str(Path(__file__).with_name('run_sicdb_case.py')),'--input',args.input,
            '--out',str(minit_output),'--device','cuda','--threads',str(threads),'--minit-only']
        if not (args.resume and (minit_output/'minit_result.pt').exists()):
            code=subprocess.run(preparation,stdout=stream,stderr=subprocess.STDOUT).returncode
            stream.flush()
            if code: return code
        cached_minit=minit_output/'minit_result.pt'
        for repeat in range(1,args.repeats+1):
            # Alternate order to reduce systematic first-run bias.
            devices=['cpu','cuda'] if repeat%2 else ['cuda','cpu']
            for device in devices:
                if any(row['repeat']==repeat and row['device']==device and row['exit_code']==0
                        and row['summary'] is not None for row in records):
                    continue
                job=f'{args.prefix}_r{repeat}_{device}'
                attempt=0
                while (root/'jobs'/job).exists():
                    attempt+=1
                    job=f'{args.prefix}_r{repeat}_{device}_retry{attempt}'
                output=root/'sicdb'/job
                command=[sys.executable,str(Path(__file__).with_name('run_logged_job.py')),
                    '--out',str(root),'--job',job,'--timeout',str(args.timeout),'--',sys.executable,
                    str(Path(__file__).with_name('run_sicdb_case.py')),
                    '--input',args.input,'--out',str(output),'--k','2',
                    '--rep',str(args.rep),'--maxiter','50','--device',device,'--threads',str(threads),
                    '--minit-cache',str(cached_minit)]
                if args.frozen_start_prefix:
                    frozen=root/'sicdb'/f'{args.frozen_start_prefix}_r{repeat}_cpu'/'checkpoints'
                    command.extend(['--initial-state-dir',str(frozen)])
                code=subprocess.run(command,stdout=stream,stderr=subprocess.STDOUT).returncode
                stream.flush()
                summary=json.loads((output/'summary.json').read_text()) if (output/'summary.json').exists() else None
                initial=pd.read_csv(output/'rep_diagnostics.csv')['initial_loglik'].iloc[:args.rep].tolist() if summary else None
                row={'job':job,'repeat':repeat,'device':device,'exit_code':code,
                    'torch_threads':threads,'summary':summary,
                    'initial_loglik':initial}
                # Initial infinities are auditable in CSV; JSON uses null.
                if initial is not None:
                    row['initial_loglik']=[v if pd.notna(v) and abs(v)!=float('inf') else None for v in initial]
                records.append(row)
                atomic_json(root/(args.prefix+'_progress.json'),records)
                print(json.dumps(row),flush=True)
                if code: return code
    return 0

if __name__=='__main__': raise SystemExit(main())
