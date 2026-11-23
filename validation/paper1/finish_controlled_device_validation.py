"""Wait for the active replay, then measure identical retained initial vectors."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time
import psutil
from run_logged_job import atomic_json,now

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',required=True)
    args=parser.parse_args()
    root=Path(args.out).resolve()
    marker=root/'controlled_device_pipeline.json'
    atomic_json(marker,{'state':'waiting_truth_replay','started':now(),'R_execution':False})
    deadline=time.monotonic()+5400
    while True:
        status=json.loads((root/'pipeline_status.json').read_text())
        if status['state']=='completed': break
        if status['state']=='failed':
            atomic_json(marker,{'state':'upstream_failed','upstream':status,'R_execution':False})
            return 1
        if time.monotonic()>deadline:
            atomic_json(marker,{'state':'wait_timeout','R_execution':False})
            return 1
        time.sleep(5)
    free=psutil.virtual_memory().available/1024**3
    if free<4:
        atomic_json(marker,{'state':'waiting_resources','available_GiB':free,'R_execution':False})
        return 2
    atomic_json(marker,{'state':'running','started':now(),'R_execution':False})
    source=r'C:\chenph\python\sicdb-derived\data\research\fastlcmm_multiorgan_shock_trajectories\transfer\fastlcmm_run_package_20260702\input\reference_subset_n300.csv'
    command=[sys.executable,str(Path(__file__).with_name('run_device_comparison.py')),
        '--out',str(root),'--input',source,'--prefix','device_n300_frozen',
        '--frozen-start-prefix','device_n300_recovered','--resume']
    with (root/'controlled_device_controller.log').open('a',encoding='utf-8') as stream:
        code=subprocess.run(command,stdout=stream,stderr=subprocess.STDOUT).returncode
        stream.flush()
        if code==0:
            atomic_json(marker,{'state':'running','stage':'full_one_pair','started':now(),'R_execution':False})
            code=subprocess.run([sys.executable,str(Path(__file__).with_name('run_full_device_pair.py')),
                '--out',str(root)],stdout=stream,stderr=subprocess.STDOUT).returncode
            stream.flush()
    atomic_json(marker,{'state':'completed' if code==0 else 'failed',
        'exit_code':code,'finished':now(),'R_execution':False})
    return code

if __name__=='__main__': raise SystemExit(main())
