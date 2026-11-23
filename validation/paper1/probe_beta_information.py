"""Owned-state information probe; no references, labels or fit selection."""
import argparse
from copy import deepcopy
import hashlib
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'src'))
import pandas as pd
import torch
from fast_lcmm._state import restore_model
from fast_lcmm._multlcmm import _prepare_multivariate
from fast_lcmm._fit import _score_diagnostics
from fast_lcmm._beta_optimizer import BetaCoordinates, _beta_curvature_direction
from software_contract_validation import save

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--source', required=True)
    parser.add_argument('--data', required=True)
    parser.add_argument('--out', required=True)
    args=parser.parse_args()
    out=Path(args.out); out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(1)
    result=torch.load(args.source,map_location='cpu',weights_only=False)
    model=restore_model(result,'cpu',torch.float64)
    data=pd.read_csv(args.data)[['ID','Time',*result.outcomes]]
    tensors=_prepare_multivariate(data,result.fixed_formula,'ID',result.random_formula,
        torch.device('cpu'),tensor_dtype=torch.float64,standardize_y=False)
    if tensors['Y'].numel()>20000: raise ValueError('Bounded diagnostic only')
    call=tuple(tensors[k] for k in ('X','Z','Y','subject_idx','N'))
    save(out/'CONTEXT.json',dict(source=str(args.source), R_used=False,truth_used=False,
        input_sha256=hashlib.sha256(Path(args.data).read_bytes()).hexdigest(),
        engine_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((ROOT/'src/fast_lcmm').glob('*.py'))}))
    state=deepcopy(model.state_dict())
    params=[(n,p) for n,p in model.named_parameters() if p.requires_grad]
    loss=model(*call)
    gs=torch.autograd.grad(loss,[p for _,p in params],allow_unused=True)
    gradients={n:g.detach().tolist() if g is not None else None for (n,p),g in zip(params,gs)}
    coords=BetaCoordinates(model,tensors)
    flat=coords.initial.detach().requires_grad_(True)
    g=torch.autograd.grad(coords.objective(flat),flat)[0]
    h=torch.autograd.functional.hessian(coords.objective,flat)
    h=(h+h.T)/2
    scale=h.diag().abs().clamp_min(1e-12).rsqrt()
    vals,vecs=torch.linalg.eigh(scale[:,None]*h*scale[None,:])
    weak=vecs[:,0]
    order=weak.abs().argsort(descending=True)
    save(out/'INITIAL.json',dict(score=_score_diagnostics(model,call),gradients=gradients,
        parameters={n:p.detach().tolist() for n,p in params},
        eigenvalues=vals.detach().tolist(),weak_direction=[dict(name=coords.names[int(i)],weight=float(weak[i])) for i in order]))
    print({'initial_score':_score_diagnostics(model,call),'weak_direction':[(coords.names[int(i)],float(weak[i])) for i in order[:5]]},flush=True)
    # Equivalent linear shear separates tiny-shape amplitude from link scale.
    shapers=[]
    for prefix,module,reference in coords.links:
        a=coords.names.index(prefix+'beta1[0]')
        s=coords.names.index(prefix+'log_beta4[0]')
        shapers.append((a,s))
    transform=torch.eye(coords.size,dtype=flat.dtype)
    for a,s in shapers: transform[s,a]=1.
    origin=flat.detach()
    def sheared(values): return coords.objective(origin+transform@values)
    zero=torch.zeros_like(flat,requires_grad=True)
    hs=torch.autograd.functional.hessian(sheared,zero); hs=(hs+hs.T)/2
    ss=hs.diag().abs().clamp_min(1e-12).rsqrt()
    gs=torch.autograd.grad(sheared(zero),zero)[0]
    sheared_eigs=torch.linalg.eigvalsh(ss[:,None]*hs*ss[None,:])
    save(out/'SHEARED.json',dict(eigenvalues=sheared_eigs.detach().tolist(),
         diagonal=hs.diag().detach().tolist(),gradient=gs.detach().tolist()))
    # Inspect actual likelihood along the weakest direction, not a penalty or constraint.
    trials=[]
    for radius in (-1.,-.1,-.01,.01,.1,1.):
        model.load_state_dict(state)
        coords.apply(flat.detach()+radius*scale.detach()*weak.detach())
        try: score=_score_diagnostics(model,call)
        except (ValueError,RuntimeError,FloatingPointError) as exc: score={'error':str(exc)}
        trials.append(dict(radius=radius,**score))
        save(out/'WEAK_DIRECTION.json',trials)
    # Repeated use of the existing, bounded helper isolates resolution work.
    from fast_lcmm._beta_optimizer import _beta_rounding_score_polish
    model.load_state_dict(state)
    corrections=[]
    rounding=max(1e-10,64*torch.finfo(torch.float64).eps*abs(float(loss.detach())))
    for _ in range(3):
        diag=_beta_rounding_score_polish(model,call,rounding)
        corrections.append(diag)
        save(out/'CORRECTIONS.json',corrections)
    print({'weak_trials':trials,'corrected_score':_score_diagnostics(model,call)},flush=True)
    model.load_state_dict(state)

if __name__=='__main__': main()
