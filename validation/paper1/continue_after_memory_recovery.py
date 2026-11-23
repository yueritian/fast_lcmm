"""Resume unfinished validation without replacing completed results or logs."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import psutil
from run_logged_job import atomic_json,now

ROOT=Path(__file__).resolve().parents[2]

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',required=True)
    args=parser.parse_args()
    root=Path(args.out).resolve()
    available=psutil.virtual_memory().available/1024**3
    if available<4:
        state={'state':'waiting_resources','stage':'device_pairs_and_truth',
            'available_ram_GiB':available,'required_start_ram_GiB':4,
            'checked':now(),'R_execution':False}
        atomic_json(root/'pipeline_status.json',state)
        print(json.dumps(state),flush=True)
        return 2
    scripts=Path(__file__).parent
    source=Path(r'C:\chenph\python\sicdb-derived\data\research\fastlcmm_multiorgan_shock_trajectories\transfer\fastlcmm_run_package_20260702\input\reference_subset_n300.csv')
    # First pre-guard CPU result is a retained pilot. New timing pairs are
    # measured together after resource recovery, not combined across pressure.
    stages=[('device_pairs_recovered',[sys.executable,str(scripts/'run_device_comparison.py'),
        '--out',str(root),'--input',str(source),'--prefix','device_n300_recovered','--resume']),
        ('truth_replay',[sys.executable,str(scripts/'run_truth_series.py'),'--out',str(root)])]
    with (root/'recovery_pipeline.log').open('a',encoding='utf-8') as stream:
        for name,command in stages:
            atomic_json(root/'pipeline_status.json',{'state':'running','stage':name,
                'started':now(),'R_execution':False})
            code=subprocess.run(command,cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT).returncode
            stream.flush()
            if code:
                atomic_json(root/'pipeline_status.json',{'state':'failed','stage':name,
                    'exit_code':code,'finished':now(),'R_execution':False})
                return code
    atomic_json(root/'pipeline_status.json',{'state':'completed','finished':now(),'R_execution':False})
    return 0

if __name__=='__main__': raise SystemExit(main())
