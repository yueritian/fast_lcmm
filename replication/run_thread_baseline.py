"""Frozen public large-input thread baseline; sequential, durable, no R."""
from pathlib import Path
import argparse,csv,json,os,shutil,sys
from common import ROOT,HERE,ARCHIVE,load,sha,write,job
from run_current_timing import ari,labels
from release_source import verify_source,verify_fitting_reference

def prepare(out,baseline,input_path=None):
    original=load(baseline/'MANIFEST.json');context=load(baseline/'cpu/CONTEXT.json')
    assert original['generated'] and original['clinical_records_used'] is False
    engine={p.relative_to(ROOT).as_posix():sha(p) for p in (ROOT/'src/fast_lcmm').glob('*.py')}
    # Verify every declared baseline module. Additive post-fit modules do not
    # alter the saved starts or the original fitting implementation.
    release=verify_source(ROOT)
    compatibility=verify_fitting_reference(context['engine_sha256'],ROOT)
    selected=Path(input_path) if input_path is not None else Path(original['input'])
    if not selected.is_file():
        selected=baseline/'input.csv'
    if not selected.is_file():
        raise FileNotFoundError('Original public input unavailable; supply --input matching its manifest checksum')
    if sha(selected)!=original['input_sha256']:raise RuntimeError('Original input differs')
    if sha(baseline/'K1/fitted_result.pt')!=context['minit_sha256']:raise RuntimeError('Original K1 differs')
    assert load(baseline/'cpu/VERIFIED.json')['audit_pass']
    out.mkdir(parents=True,exist_ok=False);shared=out/'shared';shared.mkdir();(shared/'starts').mkdir()
    shutil.copy2(selected,shared/'input.csv')
    shutil.copy2(baseline/'K1/fitted_result.pt',shared/'K1.pt')
    for i in range(1,6):shutil.copy2(baseline/'cpu/starts'/f'initial_{i}.pt',shared/'starts'/f'initial_{i}.pt')
    manifest=dict(original,input=str(shared/'input.csv'))
    write(out/'MANIFEST.json',manifest)
    configs={f'cpu{t}':dict(device='cpu',threads=t,min_available_GiB=2.75) for t in [1,4,8,16]}
    configs['gpu16']=dict(device='cuda',threads=16,min_available_GiB=3.25)
    order=list(configs);tasks=[]
    for rep,offset in [(1,0),(2,2),(3,4)]:
        for config in order[offset:]+order[:offset]:tasks.append(dict(id=f'r{rep}_{config}',repeat=rep,config=config))
    verifier=ARCHIVE/'validation/paper1/verify_search_portfolio_case.py'
    helpers=[Path(__file__),HERE/'thread_baseline_worker.py',HERE/'common.py',HERE/'logged_job.py',HERE/'atomic_io.py',
             HERE/'run_current_timing.py',HERE/'release_source.py',verifier,verifier.with_name('independent_information.py'),verifier.with_name('run_logged_job.py')]
    from datetime import date
    protocol=dict(date=date.today().isoformat(),engine_version=release['version'],baseline=str(baseline),
        fitting_reference_compatibility=compatibility,
        manifest=str(out/'MANIFEST.json'),input_sha256=manifest['input_sha256'],
        K1=str(shared/'K1.pt'),K1_sha256=sha(shared/'K1.pt'),starts=str(shared/'starts'),
        start_sha256={str(i):sha(shared/'starts'/f'initial_{i}.pt') for i in range(1,6)},
        engine_sha256=engine,helper_sha256={str(x):sha(x) for x in helpers},
        configs=configs,tasks=tasks,repetitions=3,N=6000,L=240000,M=4,K=2,rep=5,maxiter=50,dtype='float64',
        interop_threads=1,seed=manifest['seed'],verifier=str(verifier),
        timing='K2 five-start API search including replay and per-start checkpoints; excludes input preparation, shared K1, final model/posterior export and separate read-only audit; CUDA synchronized before/after search',
        old_pair_used_as_repetitions=False,order='rotate five configuration order between repetitions',
        R_jobs=0,model_source_changes=False,timeout_sec=1800,max_RSS_GiB=3,available_RAM_floor_GiB=1)
    write(out/'PROTOCOL.json',protocol)
    write(out/'OLD_PAIR.json',load(baseline/'DEVICE_COMPARISON.json'))
    print(json.dumps(dict(state='prepared',out=str(out),tasks=len(tasks),protocol_sha256=sha(out/'PROTOCOL.json'))),flush=True)

def evaluate(out,task):
    p=load(out/'PROTOCOL.json');f=out/'runs'/task['id'];native=f/'native'
    x=load(native/'RUN_SUMMARY.json');v=load(native/'VERIFIED.json')
    assert x['conv']==1 and v['audit_pass'] and x['identical_five_numeric_starts'] and x['optimizer_calls']==5
    assert v['result_sha256']==sha(native/'fitted_result.pt')==x['result_sha256']
    config=p['configs'][task['config']];context=load(native/'CONTEXT.json')
    assert context['threads']==config['threads'] and context['interop_threads']==1
    assert context['engine_sha256']==p['engine_sha256'] and context['minit_sha256']==p['K1_sha256']
    assert context['protocol_sha256']==sha(out/'PROTOCOL.json')
    ref=Path(p['baseline'])/'cpu/postprob.csv'
    score=ari(labels(native/'postprob.csv'),labels(ref))
    assert score==1 and abs(x['BIC']-load(Path(p['baseline'])/'cpu/RUN_SUMMARY.json')['BIC'])<.001
    status=load(f/'jobs/fit/final_status.json');check=load(f/'jobs/audit/final_status.json')
    assert all(z['exit_code']==0 and z['state']=='completed' and z['stop_reason'] is None for z in [status,check])
    return dict(id=task['id'],repeat=task['repeat'],config=task['config'],device=config['device'],threads=config['threads'],
        search_sec=x['fit_sec'],BIC=x['BIC'],conv=x['conv'],max_abs_raw_score=v['max_abs_original_total_score'],
        min_information_eigenvalue=v['min_information_eigenvalue'],ARI=score,identical_starts=True,
        sampled_peak_RSS_GiB=status['peak_rss_bytes']/2**30,GPU_allocated_MiB=x['gpu_peak_allocated_MiB'],
        result_sha256=x['result_sha256'],protocol_sha256=sha(out/'PROTOCOL.json'))

def run(out):
    import psutil
    p=load(out/'PROTOCOL.json');accepted=[]
    for name,h in p['helper_sha256'].items():
        if sha(name)!=h:raise RuntimeError('Frozen helper changed: '+name)
    for name,h in p['engine_sha256'].items():
        if sha(ROOT/name)!=h:raise RuntimeError('Frozen engine changed')
    for task in p['tasks']:
        folder=out/'runs'/task['id'];native=folder/'native';config=p['configs'][task['config']]
        if (folder/'ACCEPTED.json').exists():
            previous=load(folder/'ACCEPTED.json');current=evaluate(out,task)
            if previous!=current:raise RuntimeError('Accepted evidence changed')
            accepted.append(previous);continue
        if folder.exists():raise RuntimeError('Existing unaccepted run retained for inspection: '+str(folder))
        available=psutil.virtual_memory().available/2**30
        if available<config['min_available_GiB']:
            write(out/'PROGRESS.json',dict(state='resource_paused',completed=len(accepted),total=15,next=task['id'],available_GiB=available,required_GiB=config['min_available_GiB']));return
        folder.mkdir(parents=True)
        for key in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS','VECLIB_MAXIMUM_THREADS','BLIS_NUM_THREADS']:os.environ[key]=str(config['threads'])
        os.environ['CUDA_VISIBLE_DEVICES']='0' if config['device']=='cuda' else '-1'
        os.environ['PYTHONDONTWRITEBYTECODE']='1'
        write(out/'PROGRESS.json',dict(state='running',completed=len(accepted),total=15,current=task['id'],pid=os.getpid()))
        print(json.dumps(dict(event='begin',task=task['id'],completed=len(accepted))),flush=True)
        try:
            job(folder,'fit',[sys.executable,'-u',HERE/'thread_baseline_worker.py','--protocol',out/'PROTOCOL.json','--task',task['id'],'--out',native],timeout=1800,max_rss=3,min_available_gib=config['min_available_GiB'])
            # Recompute the raw row likelihood, score, information and posterior;
            # this step never calls an optimizer and is outside the search timer.
            for key in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[key]='1'
            os.environ['CUDA_VISIBLE_DEVICES']='-1'
            write(out/'PROGRESS.json',dict(state='running',phase='read_only_audit',completed=len(accepted),total=15,current=task['id'],pid=os.getpid()))
            job(folder,'audit',[sys.executable,p['verifier'],'--case',native,'--manifest',out/'MANIFEST.json','--source-root',ROOT],timeout=300,max_rss=3,min_available_gib=2.75)
            row=evaluate(out,task);write(folder/'ACCEPTED.json',row);accepted.append(row)
            write(out/'ACCEPTED_PROGRESS.json',dict(completed=len(accepted),results=accepted))
            with (out/f'SUMMARY_{len(accepted):02d}.csv').open('x',encoding='utf-8',newline='') as f:
                w=csv.DictWriter(f,fieldnames=list(row));w.writeheader();w.writerows(accepted);f.flush();os.fsync(f.fileno())
            print(json.dumps(dict(event='accepted',task=task['id'],seconds=row['search_sec'],conv=row['conv'],ARI=row['ARI'],completed=len(accepted))),flush=True)
        except BaseException as e:
            write(out/'PROGRESS.json',dict(state='stopped',completed=len(accepted),total=15,failed=task['id'],error=repr(e)));raise
    write(out/'PROGRESS.json',dict(state='completed',completed=15,total=15,results=accepted))
    print(json.dumps(dict(state='completed',completed=15)),flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True);p.add_argument('--baseline',type=Path)
    p.add_argument('--input',type=Path,help='Relocated public input; its recorded checksum must match')
    p.add_argument('--prepare',action='store_true');p.add_argument('--run',action='store_true')
    a=p.parse_args();out=a.out.resolve()
    if a.prepare:
        if a.baseline is None:p.error('--baseline required for prepare')
        prepare(out,a.baseline.resolve(),a.input)
    if a.run:run(out)
    if not (a.prepare or a.run):p.error('Choose --prepare or --run')

if __name__=='__main__':main()
