"""Bounded canonical-score search with unrepresentable beta locations held fixed."""
import argparse
from copy import deepcopy
import hashlib
import math
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'src'))
import pandas as pd
import torch
from fast_lcmm._state import restore_model
from fast_lcmm._multlcmm import _prepare_multivariate
from fast_lcmm._beta_optimizer import BetaCoordinates,_beta_rounding_score_polish
from fast_lcmm._fit import _score_diagnostics
from software_contract_validation import save

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--source',required=True)
    parser.add_argument('--data',required=True)
    parser.add_argument('--out',required=True)
    parser.add_argument('--profile-offset',type=float,default=0.)
    args=parser.parse_args()
    out=Path(args.out);out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(1)
    result=torch.load(args.source,map_location='cpu',weights_only=False)
    model=restore_model(result,'cpu',torch.float64)
    data=pd.read_csv(args.data)[['ID','Time',*result.outcomes]]
    tensors=_prepare_multivariate(data,result.fixed_formula,'ID',result.random_formula,
         torch.device('cpu'),tensor_dtype=torch.float64,standardize_y=False)
    if tensors['Y'].numel()>20000: raise ValueError('Bounded diagnostic only')
    call=tuple(tensors[k] for k in ('X','Z','Y','subject_idx','N'))
    saved_score=_score_diagnostics(model,call)
    if args.profile_offset:
        centered=BetaCoordinates(model,tensors)
        values=centered.initial.detach().clone()
        for prefix,_,_ in centered.links:
            values[centered.names.index(prefix+'beta1[0]')]+=args.profile_offset
            values[centered.names.index(prefix+'log_beta4[0]')]+=args.profile_offset
        centered.apply(values)
    before=_score_diagnostics(model,call)
    original_loss=-before['evaluated_loglik']
    rounding=max(1e-10,64*torch.finfo(torch.float64).eps*abs(original_loss))
    trace=[]
    save(out/'CONTEXT.json',dict(initial=before,saved_score=saved_score,profile_offset=args.profile_offset,R_used=False,truth_used=False,
         source_sha256=hashlib.sha256(Path(args.source).read_bytes()).hexdigest(),
         driver_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()))
    for iteration in range(6):
        coords=BetaCoordinates(model,tensors)
        bases={n:p.detach().clone() for n,p in model.named_parameters()}
        pieces=[bases[n].reshape(-1)[idx] for n,idx,_,_ in coords.specs]
        flat=torch.cat(pieces).requires_grad_(True)
        def parameters(values):
            updated=dict(bases)
            for name,idx,start,count in coords.specs:
                updated[name]=bases[name].reshape(-1).scatter(0,idx,values[start:start+count]).reshape(bases[name].shape)
            return updated
        def objective(values):return torch.func.functional_call(model,parameters(values),call)
        loss=objective(flat)
        gradient=torch.autograd.grad(loss,flat)[0]
        hessian=torch.autograd.functional.hessian(objective,flat)
        hessian=(hessian+hessian.T)/2
        movable=torch.tensor([not name.endswith('.beta3[0]') for name in coords.names])
        scale=hessian.diag().abs().clamp_min(1e-12).rsqrt()[movable]
        matrix=(hessian[:,movable]*scale).detach()
        solution=torch.linalg.lstsq(matrix,-gradient.detach(),driver='gelsd',rcond=1e-14)
        step=torch.zeros_like(flat)
        step[movable]=solution.solution*scale
        state=deepcopy(model.state_dict())
        current=_score_diagnostics(model,call)
        accepted=False
        trials=[]
        for exponent in range(5):
            model.load_state_dict(state)
            proposed=parameters(flat.detach()+step.detach()*(.5**exponent))
            with torch.no_grad():
                for name,value in proposed.items():dict(model.named_parameters())[name].copy_(value)
            correction=_beta_rounding_score_polish(model,call,rounding)
            score=_score_diagnostics(model,call)
            trials.append(dict(exponent=exponent,correction=correction,**score))
            if (math.isfinite(score['max_abs_score']) and not score['numerical_guard_active']
                    and -score['evaluated_loglik']<=original_loss+rounding
                    and score['max_abs_score']<current['max_abs_score']):
                accepted=True;break
        if not accepted:model.load_state_dict(state)
        trace.append(dict(iteration=iteration+1,rank=int(solution.rank),accepted=accepted,trials=trials))
        save(out/'TRACE.json',trace)
        if not accepted or score['score_satisfied']:break
    score=_score_diagnostics(model,call)
    coords=BetaCoordinates(model,tensors)
    h=torch.autograd.functional.hessian(coords.objective,coords.initial.detach().requires_grad_(True));h=(h+h.T)/2
    scale=h.diag().abs().clamp_min(1e-12).rsqrt()
    eigs=torch.linalg.eigvalsh(scale[:,None]*h*scale[None,:])
    save(out/'RESULT.json',dict(score=score,canonical_optimizer_information_eigenvalues=eigs.detach().tolist(),
         limitations='Owned-state correction only; not a fresh fit or convergence certification.'))
    print({'score':score,'minimum_information':float(eigs[0])},flush=True)

if __name__=='__main__':main()
