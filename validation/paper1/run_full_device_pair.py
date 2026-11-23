"""One bounded full-cohort search pair; replay CPU initial tensors on GPU."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
from run_logged_job import atomic_json,now

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',required=True)
    args=parser.parse_args()
    root=Path(args.out).resolve()
    atomic_json(root/'full_device_pipeline.json',{'state':'running','started':now(),'R_execution':False})
    baseline=root/'sicdb/full_core4_precision_k2_cuda'
    source=json.loads((baseline/'manifest.json').read_text())['input']
    progress=[]
    cpu_output=root/'sicdb/device_full_controlled_cpu'
    with (root/'device_full_controlled_controller.log').open('x',encoding='utf-8') as stream:
        for device in ('cpu','cuda'):
            job='device_full_controlled_'+device
            output=root/'sicdb'/job
            command=[sys.executable,str(Path(__file__).with_name('run_logged_job.py')),
                '--out',str(root),'--job',job,'--timeout','900','--',sys.executable,
                str(Path(__file__).with_name('run_sicdb_case.py')),'--input',source,
                '--out',str(output),'--k','2','--rep','5','--maxiter','50',
                '--device',device,'--threads','16','--minit-cache',str(baseline/'minit_result.pt')]
            if device=='cuda': command.extend(['--initial-state-dir',str(cpu_output/'checkpoints')])
            code=subprocess.run(command,stdout=stream,stderr=subprocess.STDOUT).returncode
            stream.flush()
            summary=json.loads((output/'summary.json').read_text()) if (output/'summary.json').exists() else None
            progress.append({'job':job,'repeat':1,'device':device,'exit_code':code,
                'summary':summary,'torch_threads':16,'frozen_initial_vectors':True,
                'order':'cpu_then_gpu','repeats':1})
            atomic_json(root/'device_full_controlled_progress.json',progress)
            if code:
                atomic_json(root/'full_device_pipeline.json',{'state':'failed','job':job,'exit_code':code,'finished':now(),'R_execution':False})
                return code
    atomic_json(root/'full_device_pipeline.json',{'state':'completed','finished':now(),'R_execution':False})
    return 0

if __name__=='__main__': raise SystemExit(main())
