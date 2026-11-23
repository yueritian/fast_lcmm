"""Run a predeclared public scale workload, with durable per-start checkpoints."""
import argparse
from pathlib import Path
import sys
import time
from common import ARCHIVE, ROOT, HERE, fresh_out, load, write, sha, job, finish, engine_hashes

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest',type=Path,required=True)
    p.add_argument('--out')
    p.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    p.add_argument('--max-k',type=int,choices=[2,3,4,5],default=5)
    p.add_argument('--timeout-sec',type=float,default=1800)
    a=p.parse_args()
    started=time.perf_counter()
    out=fresh_out(a.out,'public_scale_'+a.device)
    manifest=load(a.manifest)
    if not manifest.get('generated') or manifest.get('clinical_records_used') is not False:
        raise ValueError('This entry requires the public generator manifest')
    inp=Path(manifest['input'])
    if sha(inp)!=manifest['input_sha256']:
        raise ValueError('Public input checksum differs')
    write(out/'MANIFEST.json',manifest)
    before=engine_hashes()
    records=[]
    error=None
    try:
        for k in range(1,a.max_k+1):
            case=out/f'K{k}'
            command=[sys.executable,'-u',ARCHIVE/'validation/paper1/audit_optimizer_run.py',
                '--events',out/f'K{k}_checkpoints','--source-root',ROOT,
                ARCHIVE/'validation/paper1/run_search_portfolio_case.py',
                '--manifest',out/'MANIFEST.json','--out',case,'--source-root',ROOT,
                '--seed',manifest['seed'],'--ng',k,'--rep',1 if k==1 else 20,
                '--maxiter',80 if k==1 else 50,'--minit-maxiter','80','--device',a.device]
            if k>1:
                command+=['--start-result',out/f'K{k-1}'/'fitted_result.pt','--search-branches','2']
            state=job(out,f'K{k}',command,a.timeout_sec,min_available_gib=3.25 if a.device=='cuda' else 2.75)
            job(out,f'K{k}_audit',[sys.executable,ARCHIVE/'validation/paper1/verify_search_portfolio_case.py',
                '--case',case,'--manifest',out/'MANIFEST.json','--source-root',ROOT],a.timeout_sec)
            r,v=load(case/'RESULT.json'),load(case/'VERIFIED.json')
            records.append(dict(K=k,result=r,audit=v,resource=state))
            write(out/'PROGRESS.json',records)
            if r['conv']!=1 or not v['audit_pass']:
                raise RuntimeError(f'K{k} did not pass numerical checks; endpoint retained')
    except BaseException as exc:
        error=repr(exc)
        raise
    finally:
        finish(out,started,state='failed' if error else 'completed',error=error,
            input_sha256=sha(inp),seed=manifest['seed'],device=a.device,results=records,
            model_source_unchanged=engine_hashes()==before,
            covered=['v7 public Table7/Figure4; original v6 SICdb Table7/9 correspond to v7 Table11/12 and are not replaced'])

if __name__=='__main__':
    main()
