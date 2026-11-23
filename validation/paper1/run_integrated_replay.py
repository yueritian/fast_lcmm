"""Replay affected production APIs with the existing durable per-start runner."""
from __future__ import annotations
import argparse
import csv
import json
from pathlib import Path
import shutil
import subprocess
import sys
import psutil

from run_logged_job import atomic_json, now
from run_n500_cached_parity_logged_v2 import sha

ROOT = Path(__file__).resolve().parents[2]
CASES = ['lcmm_linear', 'lcmm_beta', 'lcmm_splines',
         'mult_linear_splines', 'mult_linear_linear']

def main():
    p = argparse.ArgumentParser(); p.add_argument('--out', required=True)
    args = p.parse_args(); out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=False)
    atomic_json(out/'protocol.json', {'started': now(), 'cases': CASES,
        'subjects': 500, 'K': 2, 'rep': 50, 'maxiter': 10,
        'device': 'cuda', 'seed': 13, 'R_execution': False,
        'engine_sha256': {p.relative_to(ROOT).as_posix():sha(p)
                         for p in sorted((ROOT/'src/fast_lcmm').glob('*.py'))},
        'scope': 'Complete public API searches after stationarity integration'})
    progress = []
    for name in CASES:
        if psutil.virtual_memory().available < 3.25 * 1024**3:
            atomic_json(out/'paused_resources.json', {'next_case':name,
                'timestamp':now(), 'completed':progress}); return 2
        case = out/'cases'/name; case.mkdir(parents=True, exist_ok=False)
        source = ROOT/'validation/reports/paper1_n500_20261005/cases'/name
        for f in source.iterdir():
            if f.name in ('input.csv','r_summary.csv') or f.name.endswith(('_r_parameters.csv','_r_postprob.csv')):
                shutil.copy2(f,case/f.name)
        cmd = [sys.executable,str(ROOT/'validation/paper1/run_logged_job.py'),
            '--out',str(out),'--job',name,'--timeout','900','--max-rss-gib','3',
            '--',sys.executable,'-u',str(ROOT/'validation/paper1/run_n500_cached_parity_logged_v2.py'),
            '--child','--out',str(case),'--case',name]
        with (out/'controller.log').open('ab',buffering=0) as log:
            code = subprocess.call(cmd,cwd=ROOT,stdout=log,stderr=log,
                creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        row = {'case':name,'exit_code':code,'finished':now()}
        path = case/'comparison_summary.csv'
        if path.exists():
            with path.open(encoding='utf-8-sig',newline='') as f: row['metrics']=next(csv.DictReader(f))
        progress.append(row); atomic_json(out/'progress.json',progress)
        print(json.dumps(row),flush=True)
        if code: return code
    atomic_json(out/'completed.json', {'finished':now(),'results':progress})
    return 0

if __name__=='__main__': raise SystemExit(main())
