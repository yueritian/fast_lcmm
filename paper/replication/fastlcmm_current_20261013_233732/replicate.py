"""Portable reproduction controller. Default is read-only checksum verification."""
from __future__ import annotations
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parent
def load(p): return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1024**2),b''):h.update(b)
    return h.hexdigest()
def write(p,o):
    p=Path(p);tmp=p.with_suffix(p.suffix+'.tmp')
    with tmp.open('w',encoding='utf-8') as f:
        json.dump(o,f,ensure_ascii=False,indent=2,allow_nan=False);f.flush();os.fsync(f.fileno())
    os.replace(tmp,p)
def verify():
    records=load(ROOT/'PACKAGE_MANIFEST.json')['files']
    bad=[r['path'] for r in records if not (ROOT/r['path']).is_file() or sha(ROOT/r['path'])!=r['sha256']]
    if bad:raise ValueError('Package checksums differ: '+str(bad))
    return {'files_verified':len(records),'model_fits':0,'R_jobs':0}
def source_root(label):
    return ROOT if label=='current' else ROOT/'source_snapshots'/label
def selected_tasks(plan,mode,selection):
    rows=[r for r in plan['cases'] if r['mode']==mode]
    if selection:
        names=set(selection.split(','));initial={r['label'] for r in rows if r['group'] in names or r['label'] in names}
        if not initial:raise ValueError('Selection does not match any task')
        all_rows={r['label']:r for r in rows}
        required=set(initial)
        def add(label):
            if label not in all_rows:raise ValueError('Missing dependency: '+label)
            for key in ('start_case','compare_case'):
                dependency=all_rows[label].get(key)
                if dependency and dependency not in required:required.add(dependency);add(dependency)
        for label in tuple(initial):add(label)
        rows=[r for r in rows if r['label'] in required]
    known=set()
    for row in rows:
        for k in ('start_case','compare_case'):
            if row.get(k) and row[k] not in known:raise ValueError('Plan order violates dependency: '+row[k])
        known.add(row['label'])
    return rows
def guarded_input(path,contract,report=None):
    actual=sha(path)
    if actual==contract['input_sha256']:return 'exact_file_hash'
    if report:
        r=load(report);name=contract['frozen_filename'];candidate=r.get('candidate',{}).get(name,{})
        comparison=candidate.get('comparison',{});summary=candidate.get('summary',{})
        expected=r.get('files',{}).get(name,{})
        valid=(r.get('all_frozen_contracts_pass') is True and r.get('candidate_matches_all_computational_inputs') is True
               and expected.get('sha256')==contract['input_sha256'] and candidate.get('sha256')==actual
               and summary.get('N')==contract['subjects'] and summary.get('L')==contract['rows']
               and comparison.get('same_ID_Time') is True and comparison.get('values_close') is True
               and 0<=comparison.get('atol',1)<=1e-12 and 0<=comparison.get('rtol',1)<=1e-12)
        if valid:return 'frozen_semantic_audit_at_1e-12'
    raise ValueError('Local input differs from the fixed workload; counts alone do not establish identity')
def prepare_plan(args,out,plan,rows):
    manifests={}
    for row in rows:
        name=row['manifest']
        if name in manifests:continue
        m=load(ROOT/name)
        if row['mode'] in ('sicdb','small-real'):
            if not args.authorized_sicdb:raise ValueError('Independent SICdb authorization is required')
            supplied=args.sicdb_input if row['mode']=='sicdb' else args.sicdb_subset50
            if not supplied:raise ValueError('Supply a local input path for the selected restricted group')
            input_path=Path(supplied).resolve();guarded_input(input_path,m,args.sicdb_audit_report)
        else:input_path=ROOT/m['input']
        m['input']=str(input_path);m['input_sha256']=sha(input_path)
        target=out/Path(name).name;write(target,m);manifests[name]=target
    tasks=[]
    for row in rows:
        item={k:v for k,v in row.items() if k not in ('mode','group','expected','source')}
        item['source_root']=str(source_root(row['source']))
        item['manifest']=str(manifests[row['manifest']])
        item['device']=args.device or row['device']
        item['timeout_sec']=args.timeout_sec
        item['max_rss_gib']=args.max_rss_gib
        tasks.append(item)
    return {'out':str(out),'progress_file':'PROGRESS.json','cases':tasks}
def acceptance(out,rows):
    checks=[]
    for row in rows:
        case=out/row['label'];result=case/'RESULT.json';audit=case/'VERIFIED.json'
        if not result.is_file() or not audit.is_file():
            checks.append({'case':row['label'],'status':'missing','pass':False});continue
        r,v=load(result),load(audit);expected=row['expected']
        comparable={
            'independent_original_objective_audit':v.get('audit_pass') is True,
            'conv1':r.get('conv')==1,
            'BIC_within_0_001':abs(r['BIC']-expected['BIC'])<=0.001,
            'total_score_at_most_1e_4':v['max_abs_original_total_score']<=1e-4}
        if expected.get('retained_mode_audit'):
            mode_file=case/'MODES_VERIFIED.json'
            mode_value=load(mode_file) if mode_file.is_file() else {}
            comparable['retained_states_audited']=mode_value.get('audit_pass',mode_value.get('all_modes_pass',False)) is True
        checks.append({'case':row['label'],'pass':all(comparable.values()),'checks':comparable,
                       'observed_BIC':r['BIC'],'expected_BIC':expected['BIC'],
                       'new_fit_seconds':r['fit_elapsed_sec'],'timing_is_acceptance_threshold':False})
    recovery=[]
    full_registry=load(ROOT/'REPLICATION_PLAN.json')['cases']
    for group in sorted({row['group'] for row in rows if row['mode']=='simulation'}):
        declared=[r for r in full_registry if r['mode']=='simulation' and r['group']==group]
        complete=all((out/r['label']/'RESULT.json').is_file() and (out/r['label']/'VERIFIED.json').is_file() for r in declared)
        if not complete:
            recovery.append(dict(group=group,state='full_grid_incomplete',pass_=False));continue
        results=[load(out/r['label']/'RESULT.json') for r in declared]
        selected=min(results,key=lambda r:r['BIC'])
        recovery.append(dict(group=group,state='evaluated_full_predeclared_grid',
                             selected_K=selected['K'],generated_K=selected['generated_K'],ARI=selected['truth_ARI'],
                             pass_=selected['K']==selected['generated_K'] and abs(selected['truth_ARI']-1)<=1e-12))
    completed_recovery=[r for r in recovery if r['state']=='evaluated_full_predeclared_grid']
    passed=checks and all(c['pass'] for c in checks) and all(r['pass_'] for r in completed_recovery)
    record={'state':'pass' if passed else 'incomplete_or_failed',
            'cases':checks,'R_jobs':0,'published_outputs_copied_as_new_fits':False}
    if recovery:record.update(scientific_recovery=recovery,full_group_recovery_assessed=all(r['pass_'] for r in recovery))
    write(out/'ACCEPTANCE.json',record);return record
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',nargs='?',default='verify',choices=['verify','plan','preflight','figures','public','sicdb','small-real','simulation','accept','demo'])
    p.add_argument('--out');p.add_argument('--select');p.add_argument('--device',choices=['cpu','cuda'])
    p.add_argument('--accept-mode',choices=['public','sicdb','small-real','simulation'],default='public')
    p.add_argument('--authorized-sicdb',action='store_true');p.add_argument('--sicdb-input');p.add_argument('--sicdb-subset50');p.add_argument('--sicdb-audit-report')
    p.add_argument('--timeout-sec',type=float,default=2400);p.add_argument('--max-rss-gib',type=float,default=3)
    args=p.parse_args();state=verify();plan=load(ROOT/'REPLICATION_PLAN.json')
    if args.mode=='verify':print(json.dumps(state));return 0
    if args.mode=='plan':print(json.dumps(plan,indent=2));return 0
    if args.mode=='preflight':
        versions={}
        from importlib.metadata import version
        for name in ('numpy','pandas','scipy','scikit-learn','patsy','matplotlib','torch','psutil','pyarrow','duckdb'):
            try:versions[name]=version(name)
            except Exception:versions[name]='missing'
        sys.path.insert(0,str(ROOT/'src'));import fast_lcmm,torch
        state.update(python=sys.version,dependencies=versions,engine_path=fast_lcmm.__file__,
                      cuda_available=torch.cuda.is_available(),torch_cuda=torch.version.cuda)
        print(json.dumps(state,indent=2));return 0
    if not args.out:p.error('Supply --out outside the immutable package')
    out=Path(args.out).resolve()
    if out==ROOT or ROOT in out.parents:p.error('Outputs must be outside the package')
    if args.mode=='accept':
        result=acceptance(out,selected_tasks(plan,args.accept_mode,args.select));print(json.dumps(result,indent=2));return 0 if result['state']=='pass' else 1
    if args.timeout_sec<=0 or args.max_rss_gib<=0:p.error('Resource budgets must be positive')
    if args.mode=='simulation' and args.device=='cpu':p.error('The exact frozen simulation protocol requires CUDA; use demo for CPU')
    if args.mode in ('public','sicdb','small-real','simulation','demo'):
        try:import psutil
        except ImportError:p.error('Install psutil before model execution; resource guards are required')
    rows=selected_tasks(plan,args.mode,args.select) if args.mode in ('public','sicdb','small-real','simulation') else []
    if args.mode in ('sicdb','small-real') and not args.authorized_sicdb:p.error('Independent authorization is required')
    if out.exists():p.error('Use a new output directory; prior logs are retained')
    out.mkdir(parents=True,exist_ok=False)
    write(out/'RUN_PROTOCOL.json',dict(arguments=vars(args),package_manifest_sha256=sha(ROOT/'PACKAGE_MANIFEST.json'),python=sys.version))
    try:
        if args.mode=='figures':
            subprocess.run([sys.executable,'-X','utf8',str(ROOT/'paper/scripts/make_updated_figures_20261013.py'),
                            '--tables',str(ROOT/'paper/tables/validation_20261013'),'--out',str(out/'figures')],check=True)
        elif args.mode=='demo':
            subprocess.run([sys.executable,'-X','utf8',str(ROOT/'validation/paper1/run_logged_job.py'),
                            '--out',str(out),'--job','cpu_demo','--timeout',str(args.timeout_sec),
                            '--max-rss-gib',str(args.max_rss_gib),'--',sys.executable,'-X','utf8',
                            str(ROOT/'replication_demo.py'),'--out',str(out/'demo')],check=True)
        elif args.mode=='simulation':
            for row in rows:
                root=source_root(row['source']);case=out/row['label']
                cmd=[sys.executable,'-X','utf8',str(ROOT/'replication_simulation_worker.py'),
                     '--input',str(ROOT/row['input']),'--input-sha256',row['input_sha256'],'--out',str(case),
                     '--source-root',str(root),'--k',str(row['K']),'--seed',str(row['seed'])]
                subprocess.run([sys.executable,'-X','utf8',str(ROOT/'validation/paper1/run_logged_job.py'),
                    '--out',str(out),'--job',row['label'],'--timeout',str(args.timeout_sec),'--max-rss-gib',str(args.max_rss_gib),'--',*cmd],check=True)
                subprocess.run([sys.executable,'-X','utf8',str(ROOT/'validation/paper1/run_logged_job.py'),
                    '--out',str(out),'--job',row['label']+'_audit','--timeout',str(args.timeout_sec),'--max-rss-gib',str(args.max_rss_gib),'--',
                    sys.executable,'-X','utf8',str(ROOT/'validation/paper1/verify_search_portfolio_case.py'),
                    '--case',str(case),'--manifest',str(case/'PREPROCESSING_MANIFEST.json'),'--source-root',str(root)],check=True)
        else:
            execution=prepare_plan(args,out,plan,rows);write(out/'EXECUTION_PLAN.json',execution)
            subprocess.run([sys.executable,'-X','utf8',str(ROOT/'validation/paper1/run_search_portfolio_sequence.py'),
                            '--plan',str(out/'EXECUTION_PLAN.json')],cwd=ROOT,check=True)
    finally:
        if rows:acceptance(out,rows)
    return 0 if not rows or load(out/'ACCEPTANCE.json')['state']=='pass' else 1
if __name__=='__main__':raise SystemExit(main())
