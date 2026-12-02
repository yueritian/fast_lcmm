"""Independent-device acceptance for the attached FastLCMM source and public fixtures."""
from pathlib import Path, PurePosixPath
import argparse
import hashlib
import importlib.metadata as metadata
import json
import os
import platform
import runpy
import shutil
import subprocess
import sys
import time
import traceback
import zipfile
from acceptance_intervals import POLICY, compare_numeric_field

HOME=Path(__file__).resolve().parent


def load(path):return json.loads(Path(path).read_text('utf-8-sig'))


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1024**2),b''):h.update(block)
    return h.hexdigest()


def save(path,value):
    path=Path(path);temporary=path.with_suffix(path.suffix+'.partial')
    with temporary.open('w',encoding='utf-8') as stream:
        json.dump(value,stream,ensure_ascii=False,indent=2,allow_nan=False)
        stream.flush();os.fsync(stream.fileno())
    os.replace(temporary,path)


def outer_check():
    m=load(HOME/'DELIVERY_MANIFEST.json')
    for row in m['files']:
        path=(HOME/row['path']).resolve()
        assert path.is_relative_to(HOME),row['path']
        assert path.is_file() and path.stat().st_size==row['bytes'] and sha(path)==row['sha256'],row['path']
    return m


def verify_source_tree(out):
    bundle=zipfile.ZipFile(HOME/'FastLCMM_source.zip')
    m=load(out/'SOURCE_MANIFEST.json')
    for row in m['files']:
        assert sha(out/'source'/row['path'])==row['sha256'],row['path']
    for name in ['START_HERE.md','PUBLIC_BUNDLE_MANIFEST.json']:
        assert (out/'source'/name).read_bytes()==bundle.read(name),name
    bundle.close()


def prepare(out):
    started=time.perf_counter();m=outer_check()
    out.mkdir(parents=True,exist_ok=False)
    if shutil.disk_usage(out).free<4*2**30:raise RuntimeError('At least 4 GiB free disk is required')
    with zipfile.ZipFile(HOME/'FastLCMM_source.zip') as z:
        assert z.testzip() is None
        names=z.namelist();assert len(names)==len(set(names))
        sm=json.loads(z.read('PUBLIC_BUNDLE_MANIFEST.json'))
        assert sm['git_commit']==m['source_commit'] and sm['version']==m['version']
        assert set(names)=={r['path'] for r in sm['files']}|{'START_HERE.md','PUBLIC_BUNDLE_MANIFEST.json'}
        for row in sm['files']:
            data=z.read(row['path'])
            assert hashlib.sha256(data).hexdigest()==row['sha256'] and len(data)==row['bytes']
        for name in names:
            parts=PurePosixPath(name).parts
            assert parts and '..' not in parts and not name.startswith('/') and '\\' not in name
            assert not any(':' in p for p in parts)
            path=(out/'source'/name).resolve()
            assert path.is_relative_to(out/'source')
            path.parent.mkdir(parents=True,exist_ok=True)
            with path.open('xb') as stream:stream.write(z.read(name))
    save(out/'SOURCE_MANIFEST.json',sm)
    save(out/'PREPARED.json',dict(delivery_manifest_sha256=sha(HOME/'DELIVERY_MANIFEST.json'),
        source_zip_sha256=sha(HOME/'FastLCMM_source.zip'),source_commit=m['source_commit'],
        python=sys.version,source_files=len(sm['files']),elapsed_sec=time.perf_counter()-started,
        R_runs=0,model_fits=0,random_seed='No sampling during extraction'))
    print(json.dumps(dict(state='prepared',source=str(out/'source'),output=str(out)),ensure_ascii=False))


def compare_inference(actual,reference):
    import numpy as np
    assert actual['status']==reference['status'],(actual['status'],reference['status'])
    checks={}
    for name in ['estimated_names','reported_names','derived_names','coordinate_transforms']:
        assert actual[name]==reference[name],name
    values=np.asarray(actual['estimated_values'],float);target=np.asarray(reference['estimated_values'],float)
    checks['estimated_values_match']=bool(np.allclose(values,target,rtol=1e-12,atol=1e-12))
    assert checks['estimated_values_match']
    for name in ['estimated_covariance','reported_covariance','derived_covariance']:
        left,right=np.asarray(actual[name],float),np.asarray(reference[name],float)
        assert left.shape==right.shape and np.isfinite(left).all()
        relative=float(np.linalg.norm(left-right,ord=np.inf)/max(1.,np.linalg.norm(right,ord=np.inf)))
        checks[name+'_relative_inf_error']=relative
        assert relative<=1e-5,(name,relative)
    ar={r['parameter']:r for r in actual['coefficients']}
    rr={r['parameter']:r for r in reference['coefficients']}
    assert ar.keys()==rr.keys()
    errors=[]
    checks['acceptance_policy']=POLICY
    checks['log_interval_comparisons']=[]
    transforms=dict(zip(actual['reported_names'],actual['coordinate_transforms']))
    reference_transforms=dict(zip(reference['reported_names'],reference['coordinate_transforms']))
    for name,row in rr.items():
        for field in ['estimate','SE','lower','upper']:
            expected=row.get(field);observed=ar[name].get(field)
            if expected is None:assert observed is None,(name,field)
            else:
                assert observed is not None and np.isfinite(float(observed)),(name,field)
                errors.append(abs(observed-expected)/max(1.,abs(expected)))
                decision=compare_numeric_field(observed,expected,field=field,
                    actual_row=ar[name],reference_row=row,actual_status=actual['status'],
                    reference_status=reference['status'],actual_transform=transforms.get(name),
                    reference_transform=reference_transforms.get(name))
                assert decision['accepted'],(name,field,observed,expected,decision)
                if decision['scale']=='log':
                    checks['log_interval_comparisons'].append(dict(parameter=name,field=field,**decision))
        for field in ['interval','parameter_warnings','SE_method']:
            assert ar[name].get(field)==row.get(field),(name,field)
    checks['coefficient_max_scaled_difference']=float(max(errors,default=0.))
    checks['status']=actual['status'];checks['passed']=True
    return checks


def worker(a):
    source=a.out/'source';output=a.stage_out
    for key in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[key]='1'
    os.environ['CUDA_VISIBLE_DEVICES']='-1'
    if a.package_path:sys.path.insert(0,str(a.package_path))
    import numpy as np
    import pandas as pd
    import torch
    import fast_lcmm
    from fast_lcmm import inference_mult
    package=Path(fast_lcmm.__file__).resolve().parent.parent
    release=load(source/'replication/RELEASE_SOURCE.json')
    assert fast_lcmm.__version__==release['version']
    for name,expected in release['source_sha256'].items():
        assert sha(package/name.removeprefix('src/'))==expected,name
    output.mkdir(exist_ok=False,parents=True)
    save(output/'ENVIRONMENT.json',dict(python=sys.version,executable=sys.executable,
        platform=platform.platform(),processor=platform.processor(),package=str(fast_lcmm.__file__),
        package_version=fast_lcmm.__version__,torch=torch.__version__,numpy=np.__version__,pandas=pd.__version__,
        inference_sha256=sha(Path(inference_mult.__file__)),cuda_enabled=False))
    if a.worker=='environment':return
    os.chdir(source)
    if a.worker=='saved':
        case=next(c for c in load(HOME/'CASES.json') if c['id']==a.case)
        def forbidden(*unused,**kwargs):raise AssertionError('Saved-state acceptance must not fit')
        import fast_lcmm._multlcmm as fitting
        fitting._fit_one=forbidden;torch.optim.LBFGS.step=forbidden;torch.optim.Adam.step=forbidden
        command=[str(source/'replication/inference/check_saved_inference.py'),
            '--model',str(HOME/case['model']),'--input',str(HOME/case['input']),
            '--out',str(output/'inference'),'--require-ok','--expected-status',case['expected_status']]
        if case.get('chunk_units'):command+=['--chunk-units',str(case['chunk_units'])]
        if case.get('finite_difference'):command+=['--finite-difference']
        if case.get('scaled'):command+=['--scaled-differences']
        if case.get('allow_weak_inference'):command+=['--allow-weak-inference']
        model_hash=sha(HOME/case['model']);input_hash=sha(HOME/case['input'])
        sys.argv=command
        runpy.run_path(command[0],run_name='__main__')
        comparison=compare_inference(load(output/'inference/INFERENCE.json'),load(HOME/case['reference']))
        assert sha(HOME/case['model'])==model_hash and sha(HOME/case['input'])==input_hash
        comparison.update(model_unchanged=True,input_unchanged=True,optimizer_calls=0)
        save(output/'REFERENCE_COMPARISON.json',comparison)
    elif a.worker in ['fit','compare_example']:
        if a.worker=='fit':
            sys.argv=[str(source/'paper/examples/two_marker_example.py'),'--fit','--out',str(output/'example')]
            runpy.run_path(sys.argv[0],run_name='__main__')
        result=output/'example' if a.worker=='fit' else a.example_dir.resolve()
        reference=load(HOME/'example_reference/EXPECTED.json')
        actual_input=pd.read_csv(result/'input.csv');reference_input=pd.read_csv(HOME/'example_reference/input.csv')
        assert actual_input.columns.equals(reference_input.columns) and actual_input.shape==reference_input.shape
        assert np.array_equal(actual_input[['ID','Time']],reference_input[['ID','Time']])
        assert np.allclose(actual_input.to_numpy(),reference_input.to_numpy(),rtol=1e-12,atol=1e-12)
        save(output/'INPUT_COMPARISON.json',dict(actual_sha256=sha(result/'input.csv'),
            reference_sha256=reference['input_sha256'],numeric_match=True,
            max_absolute_difference=float(np.max(np.abs(actual_input.to_numpy()-reference_input.to_numpy())))))
        fits=[]
        for k in [1,2,3]:
            model=torch.load(result/f'model_K{k}.pt',map_location='cpu',weights_only=False)
            expected=reference['fits'][str(k)]
            fits.append(dict(K=k,conv=int(model.conv),BIC=float(model.BIC),loglik=float(model.loglik)))
        save(output/'FIT_COMPARISON.json',dict(observed=fits,reference=reference['fits']))
        for fit in fits:
            expected=reference['fits'][str(fit['K'])]
            assert fit['conv']==1
            assert abs(fit['BIC']-expected['BIC'])<=1e-3,fit
        current=load(result/'inference_K2.json');expected=load(HOME/'example_reference/inference_K2.json')
        assert current['status']=='ok'
        left=pd.DataFrame(current['coefficients']).set_index('parameter')
        right=pd.DataFrame(expected['coefficients']).set_index('parameter')
        assert left.index.equals(right.index)
        assert np.allclose(left['estimate'],right['estimate'],rtol=1e-3,atol=1e-4)
        mask=right['SE'].notna();se=left.loc[mask,'SE'].to_numpy(float);rse=right.loc[mask,'SE'].to_numpy(float)
        difference=np.abs(se-rse)/np.maximum(np.abs(rse),1e-8)
        checks=dict(SE_max_relative_difference=float(max(difference)),SE_median_relative_difference=float(np.median(difference)))
        save(output/'SE_COMPARISON.json',checks)
        assert np.all(np.abs(se-rse)<=1e-6+.05*np.abs(rse)) and np.median(difference)<=.01
        from sklearn.metrics import adjusted_rand_score
        model=torch.load(result/'model_K2.pt',map_location='cpu',weights_only=False)
        actual=model.pprob[['subject_id','class']].merge(pd.read_csv(HOME/'example_reference/posterior_K2.csv'),
            on='subject_id',suffixes=('_actual','_reference'),validate='one_to_one')
        ari=float(adjusted_rand_score(actual['class_actual'],actual['class_reference']))
        assert len(actual)==model.n_subjects and ari==1.
        checks.update(ARI=ari,passed=True);save(output/'SE_COMPARISON.json',checks)


def run(a):
    started=time.perf_counter();outer_check();verify_source_tree(a.out)
    prepared=load(a.out/'PREPARED.json')
    assert prepared['delivery_manifest_sha256']==sha(HOME/'DELIVERY_MANIFEST.json')
    installed=a.package_path
    if installed is None:
        installed=Path(subprocess.check_output([sys.executable,'-c',
            'import fast_lcmm,pathlib;print(pathlib.Path(fast_lcmm.__file__).resolve().parent.parent)'],text=True).strip())
    release=load(a.out/'source/replication/RELEASE_SOURCE.json')
    installed_hashes={name:sha(installed/name.removeprefix('src/')) for name in release['source_sha256']}
    assert installed_hashes==release['source_sha256'],'Installed source differs from the release'
    import psutil
    if psutil.virtual_memory().available<2.75*2**30:raise RuntimeError('Need 2.75 GiB available RAM')
    fingerprint=dict(python=sys.version,executable=sys.executable,manifest=sha(HOME/'DELIVERY_MANIFEST.json'),
        package_path=str(installed),installed_source_hashes=installed_hashes,
        versions={name:metadata.version(name) for name in ['torch','numpy','pandas','scipy','pytest','psutil']})
    summary_file=a.out/'SUMMARY.json'
    if summary_file.exists():
        assert a.resume,'Use --resume for an existing run'
        summary=load(summary_file);assert summary['fingerprint']==fingerprint,'Resume environment changed'
        # Completed numerical results are accepted only with their original output hashes.
        for stage in summary['stages']:
            if stage['status']=='passed':
                for path,digest in stage['output_sha256'].items():assert sha(a.out/path)==digest,path
    else:summary=dict(fingerprint=fingerprint,stages=[],state='running',R_runs=0,device='cpu')
    source=a.out/'source';logger=source/'replication/logged_job.py'
    base=[sys.executable,'-X','utf8',str(Path(__file__).resolve()),'--out',str(a.out)]
    base+=['--package-path',str(installed)]
    tasks=[('environment',180,base+['--worker','environment'])]
    command=[sys.executable,'-X','utf8',str(source/'replication/validate_release.py'),'--out',str(a.out/'contracts')]
    command+=['--package-path',str(installed)]
    tasks.append(('contracts',240,command))
    for case in load(HOME/'CASES.json'):
        tasks.append((case['id'],600,base+['--worker','saved','--case',case['id']]))
    if not a.no_fit:tasks.append(('fresh_example',1800,base+['--worker','fit']))
    for label,timeout,command in tasks:
        previous=[x for x in summary['stages'] if x['stage']==label]
        if previous and previous[-1]['status']=='passed':continue
        remaining=3600-(time.perf_counter()-started)
        if remaining<5:
            summary['state']='time_budget_reached';break
        attempt=len(previous)+1;job=label+f'_attempt{attempt}'
        output=a.out/'stages'/job
        if label!='contracts':command+=['--stage-out',str(output)]
        else:
            # Retain a failed contracts directory before retrying in a fresh one.
            target=a.out/f'contracts_attempt{attempt}'
            command[command.index('--out')+1]=str(target)
        print(json.dumps(dict(event='stage_begin',stage=label,attempt=attempt)),flush=True)
        env=dict(os.environ,CUDA_VISIBLE_DEVICES='-1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
        result=subprocess.run([sys.executable,'-X','utf8',str(logger),'--out',str(a.out),'--job',job,
            '--timeout',str(min(timeout,remaining)),'--max-rss-gib','3','--',*command],cwd=source,env=env)
        status=load(a.out/'jobs'/job/'status.json')
        scope=output if label!='contracts' else target
        hashes={p.relative_to(a.out).as_posix():sha(p) for p in scope.rglob('*')
                if p.is_file() and p.suffix.lower() in ['.json','.xml','.csv','.pt']}
        summary['stages'].append(dict(stage=label,attempt=attempt,status='passed' if result.returncode==0 else 'failed',
            exit_code=result.returncode,elapsed_sec=status['elapsed_sec'],peak_rss_bytes=status['peak_rss_bytes'],
            output=scope.relative_to(a.out).as_posix(),output_sha256=hashes))
        save(summary_file,summary)
        if label=='environment' and result.returncode:break
    latest={x['stage']:x for x in summary['stages']}
    required=['environment','contracts']+[c['id'] for c in load(HOME/'CASES.json')]+['fresh_example']
    all_pass=all(latest.get(name,{}).get('status')=='passed' for name in required)
    summary.update(state='completed' if all_pass else 'incomplete',all_required_passed=all_pass,
        required_stages=required,saved_cases=10,expected_weak_cases=1,no_fit=a.no_fit,
        current_invocation_elapsed_sec=time.perf_counter()-started,source_files_unchanged=True)
    verify_source_tree(a.out);outer_check();save(summary_file,summary)
    print(json.dumps(dict(state=summary['state'],summary=str(summary_file),R_runs=0),ensure_ascii=False))
    return 0 if all_pass or (a.no_fit and all(latest.get(name,{}).get('status')=='passed' for name in required[:-1])) else 1


def collect(a):
    target=a.result_zip.resolve()
    if target.exists():raise FileExistsError('Choose a new result ZIP filename')
    if target.is_relative_to(a.out):raise ValueError('Place result ZIP outside the output directory')
    rows=[];target.parent.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(target,'x',zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(a.out.rglob('*')):
            relative=path.relative_to(a.out)
            if not path.is_file():continue
            top=relative.parts[0]
            keep=top in ['jobs','stages','installation'] or top.startswith('contracts_attempt')
            keep=keep or (len(relative.parts)==1 and path.suffix.lower() in ['.json','.md','.txt','.log','.xml','.csv'])
            if not keep:continue
            archive.write(path,relative.as_posix())
            rows.append(dict(path=relative.as_posix(),bytes=path.stat().st_size,sha256=sha(path)))
        archive.writestr('RESULT_MANIFEST.json',json.dumps(dict(files=rows,
            source_commit=load(HOME/'DELIVERY_MANIFEST.json')['source_commit'],
            delivery_manifest_sha256=sha(HOME/'DELIVERY_MANIFEST.json'),
            contents='Public synthetic acceptance results and environment/install logs'),indent=2))
    with zipfile.ZipFile(target) as archive:assert archive.testzip() is None
    print(json.dumps(dict(result_zip=str(target),sha256=sha(target),files=len(rows)),ensure_ascii=False))
    return 0


def main():
    p=argparse.ArgumentParser(description=__doc__)
    mode=p.add_mutually_exclusive_group(required=True)
    mode.add_argument('--prepare',action='store_true');mode.add_argument('--run',action='store_true')
    mode.add_argument('--collect',action='store_true')
    mode.add_argument('--worker',choices=['environment','saved','fit','compare_example'],help=argparse.SUPPRESS)
    p.add_argument('--out',type=Path,required=True);p.add_argument('--resume',action='store_true')
    p.add_argument('--no-fit',action='store_true',help='Author packaging checks only; does not complete device acceptance')
    p.add_argument('--package-path',type=Path,help='Optional isolated wheel installation directory')
    p.add_argument('--case');p.add_argument('--stage-out',type=Path)
    p.add_argument('--example-dir',type=Path,help=argparse.SUPPRESS)
    p.add_argument('--result-zip',type=Path)
    a=p.parse_args();a.out=a.out.resolve()
    if a.package_path:a.package_path=a.package_path.resolve()
    if a.prepare:prepare(a.out);return 0
    if a.worker:worker(a);return 0
    if a.collect:
        if not a.result_zip:p.error('--collect requires --result-zip')
        return collect(a)
    return run(a)


if __name__=='__main__':
    try:raise SystemExit(main())
    except Exception:
        if '--out' in sys.argv:
            out=Path(sys.argv[sys.argv.index('--out')+1]).resolve()
            if out.is_dir():
                with (out/'RUNNER_ERROR.log').open('a',encoding='utf-8') as stream:stream.write(traceback.format_exc())
        raise
