"""Authorized N=50 workflow with explicit current or historical model engine."""
import argparse
import importlib.util
from pathlib import Path
import runpy
import sys
import time
from common import ROOT,HERE,ARCHIVE,HIST,load,sha,write,fresh_out,job,finish

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',type=Path,required=True)
    p.add_argument('--audit-report',type=Path)
    p.add_argument('--authorized-sicdb',action='store_true')
    p.add_argument('--out')
    p.add_argument('--engine',choices=['current','archived'],default='current')
    p.add_argument('--worker',action='store_true',help=argparse.SUPPRESS)
    a=p.parse_args()
    if not a.authorized_sicdb:p.error('Your own independent SICdb authorization is required')
    a.input=a.input.resolve()
    if a.out:
        target=Path(a.out).resolve()
        if target.is_relative_to(ROOT) and not target.is_relative_to(ROOT/'replication_results'):
            p.error('Keep restricted output outside the repository or in ignored replication_results/')
    spec=importlib.util.spec_from_file_location('archived_guard',ARCHIVE/'replicate.py')
    guard=importlib.util.module_from_spec(spec);spec.loader.exec_module(guard)
    guard.guarded_input(a.input,load(ARCHIVE/'contracts/subset50.json'),a.audit_report)
    started=time.perf_counter()
    if a.worker:
        source=ROOT if a.engine=='current' else HIST/'source_snapshots/integrated_20261005'
        sys.path.insert(0,str(source/'src'))
        import torch
        torch.set_num_threads(1)
        import fast_lcmm
        if not Path(fast_lcmm.__file__).resolve().is_relative_to(source):
            raise RuntimeError('Wrong model engine imported')
        driver=HIST/'validation/paper1/run_sicdb_case.py'
        sys.argv=[str(driver),'--input',str(a.input),'--out',a.out,'--k','2','--markers','2',
            '--rep','5','--maxiter','10','--minit-maxiter','100','--device','cuda','--threads','1',
            '--start-strategies','lcmm_gridsearch_like','--seed','20260703']
        try:runpy.run_path(str(driver),run_name='__main__')
        except SystemExit as exc:
            if exc.code not in (None,0):raise
        write(Path(a.out)/'PAIR_SOURCE.json',dict(source=str(source),engine_selection=a.engine,
            imported_engine_file=str(Path(fast_lcmm.__file__).resolve()),engine_version=fast_lcmm.__version__,
            driver_sha256=sha(driver),input_sha256=sha(a.input),seed=20260703,
            engine_sha256={p.relative_to(source).as_posix():sha(p) for p in (source/'src/fast_lcmm').glob('*.py')}))
        return
    out=fresh_out(a.out,'Fast_sicdb_pair')
    command=[sys.executable,HERE/'run_sicdb_pair.py','--worker','--input',a.input,
        '--out',out/'fit','--authorized-sicdb','--engine',a.engine]
    if a.audit_report:command+=['--audit-report',a.audit_report.resolve()]
    job(out,'Fast_sicdb_pair',command,600)
    result=load(out/'fit/summary.json')
    finish(out,started,input_sha256=sha(a.input),seed=20260703,result=result,
        source=str(ROOT if a.engine=='current' else HIST/'source_snapshots/integrated_20261005'),
        engine_selection=a.engine,R_jobs=0,restricted=True,published_results_overwritten=False)

if __name__=='__main__':main()
