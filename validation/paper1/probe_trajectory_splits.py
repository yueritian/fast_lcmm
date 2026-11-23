"""Prototype owned-state split starts; all fits and candidate records retained."""
import argparse
import hashlib
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'src'))
import pandas as pd
import torch
from fast_lcmm import multlcmm
import fast_lcmm._multlcmm as module
from fast_lcmm._starts import posterior_trajectory_geometry,apply_posterior_trajectory_split
from software_contract_validation import save

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--source',required=True)
    parser.add_argument('--manifest',required=True)
    parser.add_argument('--seed',type=int,required=True)
    parser.add_argument('--out',required=True)
    args=parser.parse_args()
    import json
    manifest=json.loads(Path(args.manifest).read_text(encoding='utf-8-sig'))
    out=Path(args.out); out.mkdir(parents=True,exist_ok=False)
    if hashlib.sha256(Path(manifest['input']).read_bytes()).hexdigest()!=manifest['input_sha256']:
        raise ValueError('Input does not match frozen manifest')
    data=pd.read_csv(manifest['input'],usecols=['ID','Time',*manifest['markers']]).dropna().sort_values(['ID','Time'])
    data['Time01']=data['Time']/manifest['time_divisor']
    for marker in manifest['markers']:
        scale=manifest['scale'][marker]
        data[marker]=(data[marker]-scale['mean'])/scale['sd']
    save(out/'PREPROCESSING_MANIFEST.json',manifest)
    previous=torch.load(args.source,map_location='cpu',weights_only=False)
    torch.set_num_threads(1)
    original_init,original_jitter=module._init_from_prev,module._jitter_from_previous
    cache={}
    def initialize(model,prev,tensors,start_strategy='residual_quantile',split_rank=0):
        value=original_init(model,prev,tensors,start_strategy,split_rank)
        if hasattr(model,'_component_split_diagnostics'):
            model._prototype_split_index=split_rank
            if 'geometry' not in cache:
                cache['geometry']=posterior_trajectory_geometry(model,tensors,int(prev.ng))
        return value
    def jitter(model,tensors,beta_coordinates='canonical'):
        if hasattr(model,'_component_split_diagnostics') and apply_posterior_trajectory_split(
                model,cache.get('geometry'),model._prototype_split_index):
            return 'posterior_trajectory_split_prototype'
        return original_jitter(model,tensors,beta_coordinates)
    module._init_from_prev=initialize
    module._jitter_from_previous=jitter
    save(out/'CONTEXT.json',dict(R_used=False,truth_used=False,prototype=True,
        source_sha256=hashlib.sha256(Path(args.source).read_bytes()).hexdigest(),
        manifest_sha256=hashlib.sha256(Path(args.manifest).read_bytes()).hexdigest(),
        driver_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        engine_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((ROOT/'src/fast_lcmm').glob('*.py'))},
        seed=args.seed,rep=20,maxiter=50))
    begin=time.perf_counter()
    result=multlcmm(data,previous.fixed_formula,'ID',ng=previous.ng+1,
        mixture=previous.mixture_formula,random=previous.random_formula,
        link=['linear']*len(previous.outcomes),B=previous,rep=20,maxiter=50,
        seed=args.seed,device='cpu',dtype='float64',verbose=False)
    torch.save(result,out/'result.pt')
    result.pprob.to_csv(out/'postprob.csv',index=False)
    save(out/'RESULT.json',dict(loglik=result.loglik,BIC=result.BIC,conv=result.conv,
         elapsed_sec=time.perf_counter()-begin,diagnostics=result.fit_diagnostics,
         candidates=result.rep_diagnostics))
    print({'loglik':result.loglik,'BIC':result.BIC,'conv':result.conv},flush=True)

if __name__=='__main__':main()
