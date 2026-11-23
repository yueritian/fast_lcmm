"""Bounded observed-curvature audit of saved SICDB fits; never restarts search."""
import argparse
import json
from pathlib import Path
import time
import numpy as np
import pandas as pd
import torch
from fast_lcmm._state import restore_model
from fast_lcmm._multlcmm import _prepare_multivariate
from run_logged_job import atomic_json
from run_sicdb_case import atomic_torch

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--case',required=True)
    parser.add_argument('--out',required=True)
    parser.add_argument('--device',default='cuda')
    parser.add_argument('--method',choices=['curvature','scaled_lbfgs'],default='curvature')
    parser.add_argument('--state',default=None)
    args=parser.parse_args()
    case,out=Path(args.case),Path(args.out)
    out.mkdir(parents=True,exist_ok=False)
    manifest=json.loads((case/'manifest.json').read_text())
    fit=torch.load(case/'fitted_result.pt',weights_only=False,map_location='cpu')
    cols=['ID','Time',*manifest['markers']]
    path=Path(manifest['input'])
    df=pd.read_parquet(path,columns=cols) if path.suffix=='.parquet' else pd.read_csv(path,usecols=cols)
    df=df.dropna(subset=cols).sort_values(['ID','Time']).reset_index(drop=True)
    df['Time01']=df['Time']/manifest['time_divisor']
    for col,scale in manifest['scale'].items():
        df[col]=(df[col]-scale['mean'])/scale['sd']
    model=restore_model(fit,args.device,torch.float64)
    if args.state:
        model.load_state_dict(torch.load(args.state,weights_only=False,map_location=args.device)['state_dict'])
    if args.method=='scaled_lbfgs':
        # Put guarded log scales back inside their differentiable range.
        # This audit changes no production convergence rule.
        with torch.no_grad():
            model.log_sigma.clamp_(-7.9,7.9)
            for link in model.link_fns:
                if hasattr(link,'log_scale'): link.log_scale.clamp_(-7.9,7.9)
    tens=_prepare_multivariate(df,manifest['formula'],'ID','~ 1',torch.device(args.device),
        tensor_dtype=torch.float64,standardize_y=False,time_scale=fit._time_scale)
    call=(tens['X'],tens['Z'],tens['Y'],tens['subject_idx'],tens['N'])
    bases={name:p.detach().clone() for name,p in model.named_parameters()}
    specs,pieces=[],[]
    offset=0
    for name,p in model.named_parameters():
        mask=torch.full(p.shape,p.requires_grad,dtype=torch.bool,device=p.device)
        if name=='pi_logits': mask[-1]=False
        if name=='beta': mask[0,0]=False
        if name=='chol_D': mask.reshape(-1)[0]=False
        idx=mask.reshape(-1).nonzero().reshape(-1)
        if not idx.numel(): continue
        specs.append((name,idx,offset,idx.numel()))
        pieces.append(p.detach().reshape(-1)[idx])
        offset+=idx.numel()
    if offset>64: raise ValueError('Curvature audit limited to 64 free parameters')
    flat=torch.cat(pieces).requires_grad_(True)
    def loss(values):
        params=dict(bases)
        for name,idx,start,count in specs:
            params[name]=bases[name].reshape(-1).scatter(0,idx,values[start:start+count]).reshape(bases[name].shape)
        return torch.func.functional_call(model,params,call)
    def apply(values):
        with torch.no_grad():
            for name,idx,start,count in specs:
                dict(model.named_parameters())[name].copy_(bases[name].reshape(-1).scatter(0,idx,values[start:start+count]).reshape(bases[name].shape))
    started=time.perf_counter()
    records=[]
    if args.method=='scaled_lbfgs':
        optimizer=torch.optim.LBFGS([flat],max_iter=100,history_size=30,
            line_search_fn='strong_wolfe',tolerance_change=1e-15,tolerance_grad=1e-11)
        def closure():
            optimizer.zero_grad()
            value=loss(flat)/tens['N']
            value.backward()
            return value
        for iteration in range(12):
            optimizer.step(closure)
            value=loss(flat)
            gradient=torch.autograd.grad(value,flat)[0]
            row={'iteration':iteration,'loglik':-value.item(),
                'max_abs_score':gradient.abs().max().item(),'elapsed_sec':time.perf_counter()-started}
            records.append(row)
            print(json.dumps(row),flush=True)
            atomic_json(out/'audit.json',{'free_parameters':offset,'records':records})
            if row['max_abs_score']<=1e-4: break
        apply(flat)
        atomic_torch({'state_dict':{name:v.detach().cpu() for name,v in model.state_dict().items()},
            'source_case':str(case),'free_parameters':offset,'records':records},out/'audited_state.pt')
        atomic_json(out/'audit.json',{'free_parameters':offset,'records':records,
            'parameters':{name:p.detach().cpu().tolist() for name,p in model.named_parameters()},
            'elapsed_sec':time.perf_counter()-started})
        return
    for iteration in range(5):
        value=loss(flat)
        gradient=torch.autograd.grad(value,flat)[0]
        hessian=torch.autograd.functional.hessian(loss,flat)
        hessian=(hessian+hessian.T)/2
        eigenvalues,eigenvectors=torch.linalg.eigh(hessian)
        row={'iteration':iteration,'loglik':-value.item(),
            'max_abs_score':gradient.abs().max().item(),'min_eigenvalue':eigenvalues.min().item(),
            'max_eigenvalue':eigenvalues.max().item(),'elapsed_sec':time.perf_counter()-started,
            'eigenvalues':eigenvalues.detach().cpu().tolist(),
            'parameters':{name:p.detach().cpu().tolist() for name,p in model.named_parameters()},
            'gradient':gradient.detach().cpu().tolist(),
            'smallest_eigenvector':eigenvectors[:,0].detach().cpu().tolist()}
        if eigenvalues.min()<=0 or not torch.isfinite(hessian).all():
            row['stopped']='non_positive_information'
            records.append(row)
            break
        step=torch.linalg.solve(hessian,gradient)
        row['predicted_ll_gain']=0.5*torch.dot(gradient,step).item()
        row['max_parameter_step']=step.abs().max().item()
        records.append(row)
        print(json.dumps(row),flush=True)
        atomic_json(out/'audit.json',{'free_parameters':offset,'records':records})
        if row['max_abs_score']<=1e-4: break
        accepted=False
        for rate in (1.,.5,.25,.125):
            candidate=(flat-rate*step).detach().requires_grad_(True)
            candidate_value=loss(candidate)
            candidate_gradient=torch.autograd.grad(candidate_value,candidate)[0]
            if candidate_value<=value+1e-8 and candidate_gradient.abs().max()<gradient.abs().max():
                flat=candidate
                accepted=True
                break
        if not accepted:
            records[-1]['stopped']='no_score_improvement'
            break
    apply(flat)
    atomic_torch({'state_dict':{name:v.detach().cpu() for name,v in model.state_dict().items()},
        'source_case':str(case),'free_parameters':offset,'records':records},out/'audited_state.pt')
    atomic_json(out/'audit.json',{'free_parameters':offset,'records':records,'elapsed_sec':time.perf_counter()-started})

if __name__=='__main__': main()
