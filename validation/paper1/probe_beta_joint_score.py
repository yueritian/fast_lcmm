"""Bounded owned-state probe: can nuisance changes reduce canonical score?"""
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
from software_contract_validation import save


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', required=True)
    parser.add_argument('--data', required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--subject', default='ID')
    args = parser.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    result = torch.load(args.source, map_location='cpu', weights_only=False)
    model = restore_model(result, 'cpu', torch.float64)
    from fast_lcmm._spec import validate_formula
    data = pd.read_csv(args.data)
    _, time_col, _, _ = validate_formula(result.fixed_formula, None, result.random_formula, data, result.ng)
    data = data[[args.subject, time_col, *result.outcomes]]
    tensors = _prepare_multivariate(data, result.fixed_formula, args.subject,
        result.random_formula, torch.device('cpu'), tensor_dtype=torch.float64, standardize_y=False)
    if tensors['Y'].numel() > 20000: raise ValueError('bounded probe only')
    call = tuple(tensors[k] for k in ('X','Z','Y','subject_idx','N'))
    trainable = [(name,p) for name,p in model.named_parameters() if p.requires_grad]
    initial = _score_diagnostics(model, call)
    save(out/'CONTEXT.json', dict(initial=initial, R_used=False, truth_used=False,
        source_sha256=hashlib.sha256(Path(args.source).read_bytes()).hexdigest(),
        engine_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest()
                      for p in sorted((ROOT/'src/fast_lcmm').glob('*.py'))}))
    all_trials = []
    baseline = deepcopy(model.state_dict())
    loss = model(*call)
    gradients = torch.autograd.grad(loss, [p for _,p in trainable], create_graph=True, allow_unused=True)
    trainable = [(name,p) for (name,p),g in zip(trainable,gradients) if g is not None]
    gradients = [g for g in gradients if g is not None]
    worst = max(range(len(gradients)), key=lambda i:float(gradients[i].detach().abs().max()))
    target = gradients[worst].reshape(-1)[gradients[worst].detach().abs().argmax()]
    mixed = torch.autograd.grad(target, [p for _,p in trainable], allow_unused=True)
    for (name,p), derivative in zip(trainable,mixed):
        if derivative is None or derivative.numel() > 1 or 'beta3' in name: continue
        slope = float(derivative.detach())
        if not math.isfinite(slope) or slope == 0: continue
        model.load_state_dict(baseline)
        trace=[]
        for iteration in range(8):
            value = model(*call)
            gs = torch.autograd.grad(value, [param for _,param in trainable], create_graph=True)
            gt = gs[worst].reshape(-1)[gradients[worst].detach().abs().argmax()]
            d = torch.autograd.grad(gt,p)[0]
            step = float((gt/d).detach())
            if not math.isfinite(step) or abs(step) > 1e-4*(1+float(p.detach().abs())): break
            with torch.no_grad(): p.sub_(step)
            score = _score_diagnostics(model,call)
            trace.append(dict(iteration=iteration+1, step=step, value=float(p.detach()), **score))
            save(out/'TRIALS.json', all_trials+[dict(parameter=name,trace=trace)])
        all_trials.append(dict(parameter=name,trace=trace))
    model.load_state_dict(baseline)
    save(out/'RESULT.json',dict(target=trainable[worst][0],trials=all_trials,
         limitation='Owned-state scalar corrections only; no complete search or information certification.'))
    print({'target':trainable[worst][0],'best_trial_scores':[
        (t['parameter'],min((row['max_abs_score'] for row in t['trace']),default=None)) for t in all_trials]},flush=True)


if __name__ == '__main__': main()
