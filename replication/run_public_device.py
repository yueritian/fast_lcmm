"""Public full-size CPU/GPU experiment with five actual saved initial vectors."""
import argparse
import shutil
from pathlib import Path
import sys
import time
from common import ARCHIVE,ROOT,HERE,load,sha,write,fresh_out,job,finish,engine_hashes

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest',type=Path,required=True)
    p.add_argument('--out')
    p.add_argument('--timeout-sec',type=float,default=1800)
    p.add_argument('--resume-from',type=Path,
        help='Reuse a verified CPU endpoint/shared K1 when the GPU attempt did not finish')
    a=p.parse_args()
    out=fresh_out(a.out,'public_device')
    started=time.perf_counter()
    manifest=load(a.manifest)
    if not manifest.get('generated') or manifest.get('clinical_records_used') is not False:
        raise ValueError('A manifest from the public generator is required')
    write(out/'MANIFEST.json',manifest)
    error=None
    records={}
    try:
        if a.resume_from:
            previous=a.resume_from.resolve()
            if (previous/'cuda/RUN_SUMMARY.json').exists():
                raise ValueError('Review an existing GPU endpoint; do not rerun it to choose a better result')
            old_manifest=load(previous/'MANIFEST.json')
            context=load(previous/'cpu/CONTEXT.json')
            cpu=load(previous/'cpu/RUN_SUMMARY.json')
            checked=load(previous/'cpu/VERIFIED.json')
            imported={Path(k).name:v for k,v in context['engine_sha256'].items()}
            if (old_manifest['input_sha256']!=manifest['input_sha256'] or sha(manifest['input'])!=manifest['input_sha256']
                or imported!=engine_hashes() or context['worker_sha256']!=sha(HERE/'device_worker.py')
                or context['seed']!=manifest['seed'] or context['rep']!=5 or context['maxiter']!=50
                or context['threads']!=16 or cpu['conv']!=1 or checked['audit_pass'] is not True
                or checked['result_sha256']!=sha(previous/'cpu/fitted_result.pt')
                or cpu['minit_sha256']!=sha(previous/'K1/fitted_result.pt')):
                raise ValueError('CPU source, input, budget, shared initialization or audit differs')
            starts={str(i):sha(previous/'cpu/starts'/f'initial_{i}.pt') for i in range(1,6)}
            shutil.copytree(previous/'K1',out/'K1')
            shutil.copytree(previous/'cpu',out/'cpu')
            old_resources=load(previous/'jobs/cpu/status.json')
            records['cpu']=dict(result=cpu,audit=checked,resources=old_resources,reused=True,origin=str(previous))
            write(out/'REUSED_CPU.json',dict(origin=str(previous),source_input_budget_and_audit_verified=True,
                saved_start_sha256=starts,shared_K1_sha256=cpu['minit_sha256']))
        else:
            job(out,'common_K1',[sys.executable,ARCHIVE/'validation/paper1/audit_optimizer_run.py',
                '--events',out/'K1_checkpoints','--source-root',ROOT,ARCHIVE/'validation/paper1/run_search_portfolio_case.py',
                '--manifest',out/'MANIFEST.json','--out',out/'K1','--source-root',ROOT,'--seed',manifest['seed'],
                '--ng','1','--rep','1','--maxiter','80','--device','cpu'],a.timeout_sec)
        for device in ('cpu','cuda'):
            if device=='cpu' and a.resume_from:
                continue
            command=[sys.executable,HERE/'device_worker.py','--manifest',out/'MANIFEST.json',
                '--minit',out/'K1/fitted_result.pt','--out',out/device,'--device',device]
            if device=='cuda':
                command+=['--replay',out/'cpu/starts']
            state=job(out,device,command,a.timeout_sec,min_available_gib=3.25 if device=='cuda' else 2.75)
            job(out,device+'_audit',[sys.executable,ARCHIVE/'validation/paper1/verify_search_portfolio_case.py',
                '--case',out/device,'--manifest',out/'MANIFEST.json','--source-root',ROOT],a.timeout_sec)
            records[device]=dict(result=load(out/device/'RUN_SUMMARY.json'),audit=load(out/device/'VERIFIED.json'),resources=state)
            write(out/'PROGRESS.json',records)
        import pandas as pd
        from sklearn.metrics import adjusted_rand_score
        cp=pd.read_csv(out/'cpu/postprob.csv')
        gp=pd.read_csv(out/'cuda/postprob.csv')
        joined=cp[['subject_id','class']].merge(gp[['subject_id','class']],on='subject_id',validate='one_to_one',suffixes=('_cpu','_cuda'))
        if len(joined)!=len(cp) or len(joined)!=len(gp):
            raise ValueError('Subject sets differ')
        c,g=records['cpu']['result'],records['cuda']['result']
        comparison=dict(cpu_sec=c['fit_sec'],gpu_sec=g['fit_sec'],cpu_over_gpu=c['fit_sec']/g['fit_sec'],
            absolute_BIC_difference=abs(c['BIC']-g['BIC']),ARI=adjusted_rand_score(joined.class_cpu,joined.class_cuda),
            identical_starts=g['identical_five_numeric_starts'],both_audits_pass=all(x['audit']['audit_pass'] for x in records.values()),
            repeats=1,order='CPU then GPU',shared_K1_excluded=True)
        comparison.update(reused_cpu=bool(a.resume_from),same_session_measurement=not bool(a.resume_from),
            timing_interpretation='recovered sessions: numerical acceptance; times descriptive' if a.resume_from else 'single-session CPU then GPU paired workflow')
        write(out/'DEVICE_COMPARISON.json',comparison)
    except BaseException as exc:
        error=repr(exc)
        raise
    finally:
        finish(out,started,state='failed' if error else 'completed',error=error,results=records,
            input_sha256=manifest['input_sha256'],seed=manifest['seed'],
            covered=['v7 public Table8 same-start device comparison; original v6 SICdb Table9 is v7 Table12'])

if __name__=='__main__':
    main()
