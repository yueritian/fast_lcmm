"""Saved-start device experiment on public data; no model implementation edits."""
import argparse
from pathlib import Path
import sys
import time
from common import ROOT,load,sha,write,finish

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest',type=Path,required=True)
    p.add_argument('--minit',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--device',choices=['cpu','cuda'],required=True)
    p.add_argument('--replay',type=Path)
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=False)
    sys.path.insert(0,str(ROOT/'src'))
    import numpy as np
    import pandas as pd
    import torch
    torch.set_num_threads(16)
    from fast_lcmm import multlcmm
    import fast_lcmm._multlcmm as module
    manifest=load(a.manifest)
    frame=pd.read_csv(manifest['input'],usecols=['ID','Time',*manifest['markers']])
    frame['Time01']=frame.Time/manifest['time_divisor']
    for m,s in manifest['scale'].items():
        frame[m]=(frame[m]-s['mean'])/s['sd']
    if sha(manifest['input'])!=manifest['input_sha256']:
        raise ValueError('Input checksum changed')
    minit=torch.load(a.minit,map_location='cpu',weights_only=False)
    hashes={p.relative_to(ROOT).as_posix():sha(p) for p in (ROOT/'src/fast_lcmm').glob('*.py')}
    write(a.out/'PREPROCESSING_MANIFEST.json',manifest)
    write(a.out/'CONTEXT.json',dict(engine_sha256=hashes,worker_sha256=sha(Path(__file__)),
        input_sha256=manifest['input_sha256'],seed=manifest['seed'],device=a.device,
        minit_sha256=sha(a.minit),rep=5,maxiter=50,threads=16))
    (a.out/'starts').mkdir()
    original=module._fit_one
    count=0
    def capture(model,*args,**kwargs):
        nonlocal count
        count+=1
        if count<=5:
            if a.replay:
                state=torch.load(a.replay/f'initial_{count}.pt',map_location='cpu',weights_only=False)
                model.load_state_dict(state)
            state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
            torch.save(state,a.out/'starts'/f'initial_{count}.pt')
        result=original(model,*args,**kwargs)
        torch.save({k:v.detach().cpu() for k,v in model.state_dict().items()},a.out/'starts'/f'finished_{count}.pt')
        return result
    module._fit_one=capture
    if a.device=='cuda':
        torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
    started=time.perf_counter()
    fit=multlcmm(data=frame,fixed=manifest['formula'],subject='ID',ng=2,random='~ 1',
        link='linear',rep=5,maxiter=50,B=minit,device=a.device,dtype='float64',
        seed=manifest['seed'],verbose=False)
    if a.device=='cuda':
        torch.cuda.synchronize()
    fit_sec=time.perf_counter()-started
    if count<5:
        raise RuntimeError('Fewer than five optimizer starts were observed')
    torch.save(fit,a.out/'fitted_result.pt')
    fit.pprob.to_csv(a.out/'postprob.csv',index=False)
    if hashes!={p.relative_to(ROOT).as_posix():sha(p) for p in (ROOT/'src/fast_lcmm').glob('*.py')}:
        raise RuntimeError('Model source changed during the device experiment')
    identical=None
    if a.replay:
        identical=all(all(torch.equal(v,torch.load(a.replay/f'initial_{i}.pt',map_location='cpu',weights_only=False)[k])
            for k,v in torch.load(a.out/'starts'/f'initial_{i}.pt',map_location='cpu',weights_only=False).items()) for i in range(1,6))
        if not identical:
            raise RuntimeError('Actual numeric start vectors differ')
    finish(a.out,started,input_sha256=manifest['input_sha256'],seed=manifest['seed'],
        device=a.device,fit_sec=fit_sec,BIC=fit.BIC,conv=fit.conv,threads=16,
        minit_sha256=sha(a.minit),identical_five_numeric_starts=identical,
        gpu_peak_allocated_MiB=torch.cuda.max_memory_allocated()/2**20 if a.device=='cuda' else None,
        scope='K2 five-start API search including checkpoint/replay I/O with saved shared K1; excludes input preparation and K1')

if __name__=='__main__':
    main()
