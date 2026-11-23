"""Bounded search experiment from an owned endpoint; never a fresh-fit result."""
import argparse
from copy import deepcopy
import math
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
import pandas as pd
import torch
from fast_lcmm._state import restore_model
from fast_lcmm._multlcmm import _prepare_multivariate
from fast_lcmm._fit import _score_diagnostics
from run_logged_job import atomic_json


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--source', required=True)
    parser.add_argument('--data', required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--iterations', type=int, default=12)
    args=parser.parse_args()
    out=Path(args.out); out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    saved=torch.load(args.source, map_location='cpu', weights_only=False)
    model=restore_model(saved, 'cpu', torch.float64)
    data=pd.read_csv(args.data, usecols=['ID','Time',*saved.outcomes])
    tens=_prepare_multivariate(data,saved.fixed_formula,'ID',saved.random_formula,
        torch.device('cpu'),tensor_dtype=torch.float64,standardize_y=False)
    call=tuple(tens[k] for k in ('X','Z','Y','subject_idx','N'))
    bases={n:p.detach().clone() for n,p in model.named_parameters()}
    pieces=[]; specs=[]; size=0
    for name,p in model.named_parameters():
        mask=torch.full(p.shape,p.requires_grad,dtype=torch.bool)
        if name=='pi_logits':mask[-1]=False
        if name=='beta':mask[0,0]=False
        if name=='chol_D':mask[:]=False
        indices=mask.reshape(-1).nonzero().reshape(-1)
        if not indices.numel():continue
        specs.append((name,indices,size,indices.numel()))
        pieces.append(p.detach().reshape(-1)[indices]);size+=indices.numel()
    if size>64 or tens['Y'].numel()*size*size>20_000_000:raise ValueError('Budget')
    def parameters(values):
        updated=dict(bases)
        for name,indices,start,count in specs:
            updated[name]=bases[name].reshape(-1).scatter(0,indices,
                values[start:start+count]).reshape(bases[name].shape)
        return updated
    def objective(values):return torch.func.functional_call(model,parameters(values),call)
    def apply(values):
        with torch.no_grad():
            for name,value in parameters(values).items():dict(model.named_parameters())[name].copy_(value)
    flat=torch.cat(pieces).requires_grad_(True)
    trace=[]
    if not 1 <= args.iterations <= 64: raise ValueError('Iteration budget')
    for iteration in range(args.iterations):
        apply(flat)
        value=objective(flat);g=torch.autograd.grad(value,flat)[0]
        h=torch.autograd.functional.hessian(objective,flat);h=(h+h.T)/2
        raw=torch.linalg.eigvalsh(h);threshold=max(1e-10,float(raw[-1])*1e-12)
        row=dict(iteration=iteration,loglik=-float(value.detach()),
            score=_score_diagnostics(model,call),min_information=float(raw[0]),
            information_threshold=threshold,positive_information=bool(raw[0]>threshold))
        trace.append(row)
        torch.save(dict(state_dict=deepcopy(model.state_dict()),row=row),out/f'point_{iteration:02d}.pt')
        atomic_json(out/'TRACE.json',dict(source=args.source,R_used=False,truth_columns_loaded=False,
            fresh_fit=False,trace=trace))
        print(row,flush=True)
        if row['positive_information'] and row['score']['score_satisfied']:break
        scale=h.diag().abs().clamp_min(1.).rsqrt()
        scaled=scale[:,None]*h*scale[None,:]
        eig,vec=torch.linalg.eigh(scaled)
        floor=max(1e-10,float(eig[-1])*1e-8)
        direction=-scale*(vec@((vec.T@(g*scale))/eig.clamp_min(floor)))
        direction=direction/max(1.,float((direction/scale).norm()))
        proposals=[('regularized_newton',direction)]
        if row['positive_information']:
            proposals.insert(0, ('identified_newton',-torch.linalg.solve(h,g)))
        if eig[0]<-floor:
            proposals.extend((f'negative_curvature_{sign}',sign*scale*vec[:,0]) for sign in (-1,1))
        best=None;rounding=max(1e-10,64*torch.finfo(torch.float64).eps*abs(float(value.detach())))
        for name,direction in proposals:
            for rate in (1.,.5,.25,.125):
                candidate=(flat+rate*direction).detach().requires_grad_(True)
                apply(candidate)
                if any(child.numerical_guard_reasons() for child in model.modules()
                    if hasattr(child,'numerical_guard_reasons')):
                    continue
                candidate_value=objective(candidate)
                cg=torch.autograd.grad(candidate_value,candidate)[0]
                loss=float(candidate_value.detach());score=float(cg.abs().max())
                if math.isfinite(loss) and math.isfinite(score) and (loss<float(value.detach())
                    or (loss<=float(value.detach())+rounding and score<float(g.abs().max()))):
                    if best is None or loss<best[0] or (loss<=best[0]+rounding and score<best[1]):
                        best=(loss,score,candidate,name,rate)
        apply(flat)
        if best is None:row['stop']='no_improving_trial';break
        row['accepted']=dict(method=best[3],rate=best[4],loglik=-best[0],free_score=best[1])
        flat=best[2]
    apply(flat)
    torch.save(model.state_dict(),out/'FINAL_STATE.pt')
    atomic_json(out/'TRACE.json',dict(source=args.source,R_used=False,truth_columns_loaded=False,
        fresh_fit=False,trace=trace,final_score=_score_diagnostics(model,call)))


if __name__=='__main__':main()
