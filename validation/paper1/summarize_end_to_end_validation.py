"""Summarize saved validation evidence, including failures and incomplete work."""
from __future__ import annotations
import argparse
import csv
import io
import json
from pathlib import Path

from run_search_portfolio_case import atomic_json, sha256

ROOT=Path(__file__).resolve().parents[2]


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig')) if path.is_file() else {}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',required=True)
    args=parser.parse_args()
    root=Path(args.root).resolve()
    rows=[]
    for plan_name in ('NONLINEAR_PLAN.json','FULL_PLAN.json'):
        plan=read(root/plan_name)
        for task in plan.get('cases',[]):
            label=task['label'];case=root/label
            result=read(case/'RESULT.json');audit=read(case/'VERIFIED.json')
            modes=read(case/'MODES_VERIFIED.json');context=read(case/'CONTEXT.json')
            job=read(root/'jobs'/label/'status.json')
            manifest=read(Path(task['manifest']))
            search=result.get('diagnostics',{}).get('mode_search',{})
            comparison=audit.get('comparison',{})
            row={'case':label,'N':manifest.get('subjects'),'L':manifest.get('rows'),
                'M':len(manifest.get('markers',[])),'links':','.join(manifest.get('links',['linear']*len(manifest.get('markers',[])))),
                'K':task['K'],'branches':task['search_branches'],'seed':task['seed'],
                'rep':context.get('effective_rep',task['rep']),
                'maxiter':context.get('effective_maxiter',task['maxiter']),
                'device':task['device'],'state':result.get('status',job.get('state','not_started')),
                'conv':result.get('conv'),'loglik':result.get('loglik'),'BIC':result.get('BIC'),
                'fit_sec':result.get('fit_elapsed_sec'),'peak_rss_bytes':job.get('peak_rss_bytes'),
                'gpu_peak_bytes':result.get('gpu_peak_allocated_bytes'),
                'independent_audit_pass':audit.get('audit_pass'),
                'full_score':audit.get('max_abs_original_total_score'),
                'min_information':audit.get('min_information_eigenvalue'),
                'retained_modes_audit_pass':modes.get('audit_pass'),
                'retained_count':modes.get('retained_count'),
                'alternate_loaded':search.get('alternative',{}).get('loaded'),
                'optimizer_calls':search.get('optimized_start_count'),
                'delta_BIC':comparison.get('delta_BIC'),'ARI':comparison.get('ARI'),
                'same_B':comparison.get('same_initialization_result'),
                'error':result.get('error',job.get('stop_reason'))}
            row['verified']=bool(audit.get('audit_pass') and
                (task['search_branches']==1 or modes.get('audit_pass')))
            rows.append(row)
    saved=sum(row['conv'] is not None for row in rows)
    passed=sum(row['verified'] for row in rows)
    failed=[row['case'] for row in rows if row['independent_audit_pass'] is False
        or row['retained_modes_audit_pass'] is False or row['state']=='failed']
    frozen=read(root/'SOURCE_MANIFEST.json')
    source_ok=all(sha256(root/'SOURCE'/name)==digest for name,digest in frozen['engine'].items())
    current_source_ok=all(sha256(ROOT/name)==digest for name,digest in frozen['engine'].items())
    papers_ok=all(sha256(ROOT/name)==digest for name,digest in frozen['papers'].items())
    revision=read(root/'VALIDATION_HELPER_REVISION.json')
    helpers_ok=all(sha256(ROOT/name)==digest for name,digest in revision.get('helpers',frozen['helpers']).items())
    jobs=[read(p) for p in (root/'jobs').glob('*/status.json')]
    historical_failures=[{'job':job['job'],'state':job['state'],'exit_code':job.get('exit_code'),
                         'stop_reason':job.get('stop_reason'),'stderr':job.get('stderr')}
                        for job in jobs if job['state']=='failed']
    disk_bytes=sum(p.stat().st_size for p in root.rglob('*') if p.is_file())
    report={'state':'completed' if passed==len(rows) and not failed else 'failed' if failed else 'in_progress',
        'scope':'Current frozen software: continuous nonlinear small cohorts and full hourly SICdb',
        'counts':{'planned_fits':len(rows),'saved_fits':saved,'independently_verified_fits':passed,
                  'independently_verified_alternate_states':sum(row.get('retained_count') or 0 for row in rows if row['verified'])},
        'failures':failed,'source_snapshot_unchanged':source_ok,'current_production_source_unchanged':current_source_ok,
        'validation_helpers_unchanged':helpers_ok,'paper_unchanged':papers_ok,
        'validation_helper_revision':revision,
        'historical_job_failures_preserved':historical_failures,
        'R_execution':any(job.get('r_enabled',False) for job in jobs),
        'resource_summary':{'peak_job_rss_bytes':max([job.get('peak_rss_bytes',0) for job in jobs] or [0]),
                            'current_disk_bytes':disk_bytes},
        'next_unverified':[row['case'] for row in rows if not row['verified']],
        'limitations':['Finite multistart does not certify a global optimum.',
                       'Only the named frozen hourly SICdb input is included; no minute-level claim.',
                       'R is not rerun; elapsed time is recorded without an acceleration claim.'],
        'cases':rows,'comparison_table':'COMPARISON_TABLE.csv'}
    atomic_json(root/'VALIDATION_REPORT.json',report)
    table=io.StringIO(newline='')
    writer=csv.DictWriter(table,fieldnames=list(rows[0]))
    writer.writeheader();writer.writerows(rows)
    temporary=root/'COMPARISON_TABLE.csv.tmp'
    temporary.write_text(table.getvalue(),encoding='utf-8-sig',newline='')
    temporary.replace(root/'COMPARISON_TABLE.csv')
    atomic_json(root/'STATUS.json',{key:report[key] for key in ('state','counts','failures','paper_unchanged','R_execution','next_unverified')})
    print(json.dumps({key:report[key] for key in ('state','counts','failures','next_unverified')},ensure_ascii=False))


if __name__=='__main__':main()
