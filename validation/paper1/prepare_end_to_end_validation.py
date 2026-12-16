"""Freeze validation inputs and a serial, independently audited fit plan."""
from __future__ import annotations
import datetime as dt
import json
from pathlib import Path
import shutil

from run_search_portfolio_case import atomic_json, sha256

ROOT = Path(__file__).resolve().parents[2]


def main():
    import pandas as pd
    stamp = dt.datetime.now().strftime('%Y%m%d_%H%M%S')
    out = ROOT/'validation/reports'/f'end_to_end_validation_{stamp}'
    out.mkdir(exist_ok=False)
    frozen = out/'SOURCE'
    package = frozen/'src/fast_lcmm'
    package.mkdir(parents=True)
    for source in sorted((ROOT/'src/fast_lcmm').glob('*.py')):
        shutil.copy2(source, package/source.name)
    manifests = {}
    cases = []
    inputs = [
        ('beta_control', ROOT/'validation/reports/software_contract_20261008_161335/independent_cpu_guard/beta_multlcmm_warn/input.csv', ['Y','Y2'], ['linear','beta'], 88691),
        ('beta_difficult', ROOT/'validation/reports/paper1_20261005_112644/parity/mult_linear_beta/input.csv', ['Y_cont1','Y_beta'], ['linear','beta'], 88691),
        ('spline', ROOT/'validation/reports/paper1_integrated_20261005/api_replay/cases/mult_linear_splines/input.csv', ['Y_cont1','Y_spline'], ['linear','splines'], 20260703),
    ]
    for label, path, markers, links, seed in inputs:
        data = pd.read_csv(path, usecols=['ID','Time',*markers]).dropna().sort_values(['ID','Time'])
        manifest = {'input':str(path), 'input_sha256':sha256(path),
            'formula':' + '.join(markers)+' ~ Time + I(Time^2)', 'markers':markers,
            'scale':{marker:{'mean':0.,'sd':1.} for marker in markers}, 'time_divisor':1.,
            'links':links, 'intnodes':5, 'node_type':'quant', 'epsY':0.5,
            'subjects':int(data.ID.nunique()), 'rows':len(data),
            'fitting_columns':['ID','Time',*markers], 'truth_supplied_to_fitting':False}
        path_out = out/f'{label}_manifest.json'
        atomic_json(path_out,manifest)
        manifests[label] = str(path_out)
        def task(name, K, branches=1, start=None, compare=None):
            row={'label':label+'_'+name, 'manifest':str(path_out), 'K':K, 'seed':seed,
                'rep':5, 'maxiter':80, 'minit_maxiter':80, 'source_root':str(frozen),
                'device':'cpu', 'search_branches':branches, 'timeout_sec':1200, 'max_rss_gib':3}
            if start: row['start_case']=label+'_'+start
            if compare: row.update(compare_case=label+'_'+compare, controlled_same_start=True)
            return row
        cases.extend([task('K1',1), task('single_K2',2,start='K1'),
                      task('mode_K2',2,2,'K1','single_K2'), task('mode_K3',3,2,'mode_K2')])
    plan={'out':str(out), 'progress_file':'NONLINEAR_PROGRESS.json', 'cases':cases,
        'scope':'Serial fresh continuous nonlinear fits, original-row independent audits, no R or manuscript changes',
        'estimated_fit_minutes':15, 'estimated_audit_minutes':5,
        'estimated_output_mib':100, 'resource_limits':{'rss_gib':3,'min_system_available_gib':1}}
    atomic_json(out/'NONLINEAR_PLAN.json',plan)
    full_original=ROOT/'validation/reports/large_linear_resolution_20261012_071500/fresh/full_K2/manifest.json'
    full=json.loads(full_original.read_text(encoding='utf-8-sig'))
    atomic_json(out/'full_manifest.json',full)
    full_cases=[]
    def full_task(label,K,branches=2,start=None,compare=None):
        row={'label':label,'manifest':str(out/'full_manifest.json'),'K':K,'seed':full['seed'],
            'rep':full['rep'],'maxiter':full['maxiter'],'minit_maxiter':full['minit_maxiter'],
            'source_root':str(frozen),'device':'cuda','search_branches':branches,
            'timeout_sec':2400,'max_rss_gib':3}
        if start: row['start_case']=start
        if compare: row.update(compare_case=compare,controlled_same_start=True)
        return row
    full_cases.extend([full_task('full_K1',1),full_task('full_single_K2',2,1,'full_K1'),
        full_task('full_mode_K2',2,2,'full_K1','full_single_K2')])
    for K in (3,4,5):
        full_cases.append(full_task(f'full_mode_K{K}',K,2,f'full_mode_K{K-1}'))
    atomic_json(out/'FULL_PLAN.json',{'out':str(out),'progress_file':'FULL_PROGRESS.json',
        'cases':full_cases,'scope':'Full hourly SICdb; one unchanged-B comparison at K2, then native K expansion',
        'estimated_fit_minutes':35,'estimated_audit_minutes':10,'estimated_output_mib':100,
        'resource_limits':{'rss_gib':3,'min_system_available_gib':1}})
    paper_paths=[ROOT/'paper/manuscript/manuscript_zh_v2_reviewed_20261005.md',
                 ROOT/'paper/manuscript/FastLCMM_\u4e2d\u6587\u8bba\u6587_JSS_\u6b63\u5f0f\u6392\u7248_20261006.docx']
    atomic_json(out/'SOURCE_MANIFEST.json',{
        'engine':{str(p.relative_to(frozen)).replace('\\','/'):sha256(p) for p in sorted(package.glob('*.py'))},
        'helpers':{str(p.relative_to(ROOT)).replace('\\','/'):sha256(p) for p in [Path(__file__),
            ROOT/'validation/paper1/run_search_portfolio_case.py',ROOT/'validation/paper1/verify_search_portfolio_case.py',
            ROOT/'validation/paper1/verify_retained_modes.py',ROOT/'validation/paper1/run_search_portfolio_sequence.py']},
        'papers':{str(p.relative_to(ROOT)).replace('\\','/'):sha256(p) for p in paper_paths},
        'R_execution':False,'production_source_modified':False})
    atomic_json(out/'STATUS.json',{'state':'prepared','R_execution':False,'paper_modified':False})
    print(json.dumps({'out':str(out),'nonlinear_cases':len(cases),'full_cases':len(full_cases),
                      'manifests':manifests},ensure_ascii=False))


if __name__=='__main__':main()
