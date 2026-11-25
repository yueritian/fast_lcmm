"""Replay the original public five starts with a declared thread configuration."""
import argparse,json,os,sys,time
from pathlib import Path
from common import ROOT,load,sha,write,finish

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--protocol',type=Path,required=True)
    p.add_argument('--task',required=True)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();protocol=load(a.protocol)
    task=next(x for x in protocol['tasks'] if x['id']==a.task)
    config=protocol['configs'][task['config']]
    sys.path.insert(0,str(ROOT/'src'))
    import numpy as np
    import pandas as pd
    import torch
    import fast_lcmm
    from fast_lcmm import multlcmm
    import fast_lcmm._multlcmm as module
    torch.set_num_threads(config['threads']);torch.set_num_interop_threads(1)
    if Path(fast_lcmm.__file__).resolve().parent!=ROOT/'src/fast_lcmm':raise RuntimeError('Wrong source import')
    for name,h in protocol['engine_sha256'].items():
        if sha(ROOT/name)!=h:raise RuntimeError('Model source changed: '+name)
    manifest=load(protocol['manifest'])
    if sha(manifest['input'])!=manifest['input_sha256']:raise RuntimeError('Input changed')
    minit_path=Path(protocol['K1']);replay=Path(protocol['starts'])
    if sha(minit_path)!=protocol['K1_sha256']:raise RuntimeError('Shared K1 changed')
    for i,h in protocol['start_sha256'].items():
        if sha(replay/f'initial_{i}.pt')!=h:raise RuntimeError('Shared start changed')
    frame=pd.read_csv(manifest['input'],usecols=['ID','Time',*manifest['markers']])
    frame['Time01']=frame.Time/manifest['time_divisor']
    for name,scale in manifest['scale'].items():frame[name]=(frame[name]-scale['mean'])/scale['sd']
    if len(frame)!=240000 or frame.ID.nunique()!=6000:raise RuntimeError('Input shape changed')
    minit=torch.load(minit_path,map_location='cpu',weights_only=False)
    if minit.conv!=1 or minit.ng!=1:raise RuntimeError('Shared initialization invalid')
    a.out.mkdir(parents=True,exist_ok=False);(a.out/'starts').mkdir()
    write(a.out/'PREPROCESSING_MANIFEST.json',manifest)
    write(a.out/'CONTEXT.json',dict(engine_sha256=protocol['engine_sha256'],
        worker_sha256=sha(Path(__file__)),input_sha256=manifest['input_sha256'],
        seed=manifest['seed'],device=config['device'],minit_sha256=sha(minit_path),
        rep=5,maxiter=50,threads=torch.get_num_threads(),interop_threads=torch.get_num_interop_threads(),
        imported_engine=str(fast_lcmm.__file__),version=fast_lcmm.__version__,
        torch_version=torch.__version__,numpy_version=np.__version__,pandas_version=pd.__version__,
        math_threads={k:os.environ.get(k) for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']},
        protocol_sha256=sha(a.protocol),task=task,actual_start_replay=True))
    def save(obj,path):
        temp=path.with_suffix(path.suffix+'.partial')
        with temp.open('wb') as f:torch.save(obj,f);f.flush();os.fsync(f.fileno())
        os.replace(temp,path)
    def event(x):
        with (a.out/'events.jsonl').open('a',encoding='utf-8') as f:
            f.write(json.dumps(x)+'\n');f.flush();os.fsync(f.fileno())
        print(json.dumps(x),flush=True)
    original=module._fit_one;count=0;identical=[]
    def capture(model,*args,**kwargs):
        nonlocal count
        count+=1;i=count
        if i>5:raise RuntimeError('Unexpected additional optimizer start; retained for review')
        state=torch.load(replay/f'initial_{i}.pt',map_location='cpu',weights_only=False)
        model.load_state_dict(state)
        actual={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        same=set(actual)==set(state) and all(torch.equal(actual[k],state[k]) for k in state)
        if not same:raise RuntimeError('Numeric replay differs')
        identical.append(same);save(actual,a.out/'starts'/f'initial_{i}.pt')
        event(dict(event='start_begin',ordinal=i,identical=True))
        t=time.perf_counter()
        try:result=original(model,*args,**kwargs)
        except BaseException as exc:
            save(dict(state={k:v.detach().cpu() for k,v in model.state_dict().items()},error=repr(exc)),a.out/'starts'/f'interrupted_{i}.pt');raise
        save({k:v.detach().cpu() for k,v in model.state_dict().items()},a.out/'starts'/f'finished_{i}.pt')
        event(dict(event='start_finished',ordinal=i,elapsed_sec=time.perf_counter()-t,
                   loglik=float(result[0]),converged=bool(result[1]),iterations=int(result[2])))
        return result
    module._fit_one=capture
    device=config['device']
    if device=='cuda':
        if not torch.cuda.is_available():raise RuntimeError('CUDA required, no fallback')
        torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
    started=time.perf_counter()
    fit=multlcmm(data=frame,fixed=manifest['formula'],subject='ID',ng=2,random='~ 1',
        link='linear',rep=5,maxiter=50,B=minit,device=device,dtype='float64',seed=manifest['seed'],verbose=False)
    if device=='cuda':torch.cuda.synchronize()
    fit_sec=time.perf_counter()-started
    save(fit,a.out/'fitted_result.pt');fit.pprob.to_csv(a.out/'postprob.csv',index=False)
    if count!=5 or not all(identical):raise RuntimeError('Expected five identical starts')
    if protocol['engine_sha256']!={x.relative_to(ROOT).as_posix():sha(x) for x in (ROOT/'src/fast_lcmm').glob('*.py')}:raise RuntimeError('Engine changed')
    finish(a.out,started,input_sha256=manifest['input_sha256'],seed=manifest['seed'],
        device=device,fit_sec=fit_sec,BIC=fit.BIC,loglik=fit.loglik,conv=fit.conv,npm=fit.npm,
        threads=config['threads'],interop_threads=1,minit_sha256=sha(minit_path),
        identical_five_numeric_starts=True,optimizer_calls=count,
        gpu_peak_allocated_MiB=torch.cuda.max_memory_allocated()/2**20 if device=='cuda' else None,
        scope=protocol['timing'],result_sha256=sha(a.out/'fitted_result.pt'))
    if fit.conv!=1:raise RuntimeError('Final model not converged; results retained')

if __name__=='__main__':main()
