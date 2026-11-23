"""Sequential fresh fits against the preserved matrix, with isolated logs."""
import argparse
import csv
import datetime
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import traceback
from run_logged_job import atomic_json

ROOT=Path(__file__).resolve().parents[2]
OLD=ROOT/'validation/reports/truth_matrix_sequential_20261011_132646'


def read(path):return json.loads(Path(path).read_text(encoding='utf-8-sig'))
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def engine():return {p.relative_to(ROOT).as_posix():sha(p) for p in sorted((ROOT/'src/fast_lcmm').glob('*.py'))}
def now():return datetime.datetime.now().astimezone().isoformat()


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',required=True)
    parser.add_argument('--indices',default='9,26,30,1,12,25,29')
    args=parser.parse_args()
    out=Path(args.out).resolve();out.mkdir(parents=True,exist_ok=False)
    indices=[int(i) for i in args.indices.split(',')]
    if len(indices)!=len(set(indices)):raise ValueError('Repeated candidate')
    old={r['index']:r for r in read(OLD/'PROGRESS.json')}
    source=engine()
    helper_paths=['validation/paper1/run_truth_candidate.py','validation/paper1/audit_optimizer_run.py',
        'validation/paper1/run_linear_search_regression.py','validation/paper1/diagnose_linear_curvature.py',
        'validation/benchmarks/simulation_truth_recovery/scripts/fit_truth_recovery.py',
        'validation/paper1/run_logged_job.py',
        'paper/scripts/replication_job_logger.py','tests/test_stationarity_polish.py']
    helpers={p:sha(ROOT/p) for p in helper_paths}
    manuscripts={p.relative_to(ROOT).as_posix():sha(p) for p in (ROOT/'paper/manuscript').glob('*') if p.is_file()}
    manifest=out/'SOURCE_MANIFEST.json'
    atomic_json(manifest,dict(engine_sha256=source,helper_sha256=helpers,
        manuscript_sha256=manuscripts,created=now()))
    snapshot=out/'SOURCE_SNAPSHOT';snapshot.mkdir()
    for path in source:
        target=snapshot/path;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/path,target)
    for path in helpers:
        target=snapshot/path;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/path,target)
    plan=[{k:old[i][k] for k in ('index','dataset','K','seed','input','input_sha256')} for i in indices]
    atomic_json(out/'PLAN.json',dict(candidates=plan,controls='Original public fitting controls: CUDA float64 random_minit, rep10/max20/minit30; each K from a fresh K1',
        changed_optimizer_work='Linear finalist precision now permits up to 32 curvature iterations plus final-point information verification, instead of five. This is an optimizer-quality regression, not an equal-compute speed benchmark.',
        R_used=False,saved_endpoints_not_used_as_initialization=True,baseline=str(OLD),
        timeout_sec=600,max_RSS_GiB=2.5,minimum_available_RAM_GiB=1,
        estimated_wall_minutes='15-25 for seven candidates; sampled resource logs include K1 and verification'))
    progress=[]
    try:
        for item in plan:
            if engine()!=source:raise ValueError('Frozen production source changed')
            if any(sha(ROOT/p)!=s for p,s in helpers.items()):raise ValueError('Frozen helper source changed')
            if any(sha(ROOT/p)!=s for p,s in manuscripts.items()):raise ValueError('Manuscript changed')
            job=f"candidate_{item['index']:02d}_K{item['K']}";case=out/'candidates'/job
            atomic_json(out/'STATUS.json',dict(state='running',current=item,completed=len(progress),total=len(plan),updated=now()))
            command=[sys.executable,'-X','utf8',str(ROOT/'paper/scripts/replication_job_logger.py'),
                '--out',str(out),'--job',job,'--timeout','600','--max-rss-gib','2.5','--sample-seconds','1',
                '--',sys.executable,'-X','utf8',str(ROOT/'validation/paper1/audit_optimizer_run.py'),
                '--events',str(out/'checkpoints'/job),str(ROOT/'validation/paper1/run_truth_candidate.py'),
                '--input',item['input'],'--input-sha256',item['input_sha256'],'--out',str(case),
                '--k',str(item['K']),'--seed',str(item['seed']),'--source-manifest',str(manifest)]
            print(json.dumps(dict(event='dispatch',**item)),flush=True)
            with (out/'controller.log').open('ab',buffering=0) as log:
                task=subprocess.run(command,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,
                    creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
            resource=read(out/'jobs'/job/'status.json')
            if task.returncode:
                atomic_json(out/'STATUS.json',dict(state='stopped_on_process_error',job=job,
                    resource=resource,completed=len(progress),total=len(plan),updated=now()))
                return task.returncode
            verification=read(case/'VERIFIED.json')
            audit_command=[sys.executable,'-X','utf8',str(ROOT/'paper/scripts/replication_job_logger.py'),
                '--out',str(out),'--job',job+'_curvature','--timeout','120','--max-rss-gib','2',
                '--sample-seconds','1','--',sys.executable,'-X','utf8',
                str(ROOT/'validation/paper1/diagnose_linear_curvature.py'),
                '--source',str(case/f"K{item['K']}_fitted_result.pt"),'--data',item['input'],
                '--out',str(case/'CURVATURE_VERIFIED.json')]
            with (out/'controller.log').open('ab',buffering=0) as log:
                audit=subprocess.run(audit_command,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,
                    creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
            if audit.returncode:raise ValueError('Saved-point independent curvature audit failed')
            curvature=read(case/'CURVATURE_VERIFIED.json')
            if (verification['conv']==1 and verification['diagnostics'].get('precision_certified',False)
                    and not (curvature['positive_information'] and curvature['score']['score_satisfied'])):
                raise ValueError('Precision certification not reproduced at saved point')
            with (case/'truth_recovery_summary.csv').open(encoding='utf-8-sig',newline='') as f:
                row=next(csv.DictReader(f))
            prior=old[item['index']]
            comparison=dict(**item,previous=prior['current'],current=dict(
                conv=verification['conv'],loglik=verification['loglik'],BIC=verification['BIC'],
                score=verification['score']['max_abs_score'],truth_ARI=float(row['truth_ari']),
                fit_elapsed_sec=float(row['elapsed_sec'])),verification=verification,resource=resource,
                curvature_verification=curvature,
                curvature_resource=read(out/'jobs'/(job+'_curvature')/'status.json'),
                previous_score=prior['verification']['score']['max_abs_score'],
                delta_BIC=verification['BIC']-prior['current']['BIC'],
                delta_loglik=verification['loglik']-prior['current']['loglik'],fresh_fit=True,R_used=False)
            atomic_json(case/'COMPARISON.json',comparison)
            progress.append(comparison);atomic_json(out/'PROGRESS.json',progress)
            atomic_json(out/'STATUS.json',dict(state='compared',completed=len(progress),total=len(plan),updated=now()))
            print(json.dumps(dict(event='compared',index=item['index'],**comparison['current'],
                delta_BIC=comparison['delta_BIC'],elapsed_sec=resource['elapsed_sec'])),flush=True)
        atomic_json(out/'STATUS.json',dict(state='completed',completed=len(progress),total=len(plan),
            optimizer_conv1_count=sum(r['current']['conv']==1 for r in progress),
            independently_verified_information_count=sum(r['curvature_verification']['positive_information']
                and r['curvature_verification']['score']['score_satisfied'] for r in progress),
            logged_elapsed_sec=sum(r['resource']['elapsed_sec'] for r in progress),
            peak_RSS_bytes=max(r['resource']['peak_rss_bytes'] for r in progress),updated=now()))
    except Exception:
        (out/'controller_error.log').write_text(traceback.format_exc(),encoding='utf-8')
        atomic_json(out/'STATUS.json',dict(state='controller_error',completed=len(progress),total=len(plan),updated=now()))
        raise
    return 0


if __name__=='__main__':raise SystemExit(main())
