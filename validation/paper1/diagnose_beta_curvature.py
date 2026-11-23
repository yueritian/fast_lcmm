"""Inspect optimizer conditioning at an owned saved state, without refitting."""
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'src'))
import torch
import pandas as pd
from fast_lcmm._fit import _score_diagnostics
from fast_lcmm._state import restore_model
from fast_lcmm._multlcmm import CommonLatentProcessLCMM, _prepare_multivariate
from software_contract_validation import save


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', required=True)
    parser.add_argument('--data', required=True)
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    loaded = torch.load(args.source, map_location='cpu', weights_only=False)
    data = pd.read_csv(args.data)
    if isinstance(loaded, dict):
        model = CommonLatentProcessLCMM(loaded['K'], loaded['p'], loaded['q'], loaded['M'],
            link_names=loaded['link_names'], link_kwargs=[{'trainable': True}, {'epsY': .5}]).double()
        model.load_state_dict(loaded['state_dict'])
        for link in model.link_fns:
            if hasattr(link, '_range_fitted'): link._range_fitted = True
        fixed = 'Y_cont1 + Y_beta ~ Time + I(Time^2)'
    else:
        model = restore_model(loaded, 'cpu'); fixed = loaded.fixed_formula
    tens = _prepare_multivariate(data, fixed, 'ID', '~ 1', torch.device('cpu'),
        tensor_dtype=torch.float64, standardize_y=False)
    call = tuple(tens[k] for k in ('X', 'Z', 'Y', 'subject_idx', 'N'))
    bases = {name: p.detach().clone() for name, p in model.named_parameters()}
    specs, pieces, names, size = [], [], [], 0
    for name, parameter in model.named_parameters():
        mask = torch.full(parameter.shape, parameter.requires_grad, dtype=torch.bool)
        if name == 'pi_logits': mask[-1] = False
        if name == 'beta': mask[0, 0] = False
        if name == 'chol_D': mask[:] = False
        indices = mask.reshape(-1).nonzero().reshape(-1)
        if not indices.numel(): continue
        specs.append((name, indices, size, indices.numel()))
        pieces.append(parameter.detach().reshape(-1)[indices]); size += indices.numel()
        names += [f'{name}[{int(i)}]' for i in indices]
    flat = torch.cat(pieces).requires_grad_(True)
    def parameters(values):
        updated = dict(bases)
        for name, indices, start, count in specs:
            updated[name] = bases[name].reshape(-1).scatter(0, indices,
                values[start:start+count]).reshape(bases[name].shape)
        return updated
    def objective(values): return torch.func.functional_call(model, parameters(values), call)
    value = objective(flat); gradient = torch.autograd.grad(value, flat)[0]
    hessian = torch.autograd.functional.hessian(objective, flat)
    hessian = (hessian+hessian.T)/2
    curvature = hessian.diag().abs()
    scale = curvature.clamp_min(torch.finfo(torch.float64).tiny).rsqrt()
    standardized = scale[:, None]*hessian*scale[None, :]
    raw_eigen = torch.linalg.eigvalsh(hessian)
    standardized_eigen = torch.linalg.eigvalsh(standardized)
    rows = []
    if float(standardized_eigen[0]) > 0:
        normalized_step = torch.linalg.solve(standardized, gradient*scale)
        step = normalized_step*scale
        for rate in [1., .5, .25, .125, .0625]:
            try:
                candidate = (flat-rate*step).detach().requires_grad_(True)
                candidate_loss = objective(candidate)
                candidate_gradient = torch.autograd.grad(candidate_loss, candidate)[0]
                rows.append({'rate': rate, 'loglik': -float(candidate_loss.detach()),
                             'score': float(candidate_gradient.abs().max())})
            except Exception as error: rows.append({'rate': rate, 'error': repr(error)})
    result = {'initial_score': _score_diagnostics(model, call), 'free_parameters': names,
        'gradient': gradient.detach().tolist(), 'hessian': hessian.detach().tolist(),
        'raw_eigenvalues': raw_eigen.detach().tolist(),
        'scaled_eigenvalues': standardized_eigen.detach().tolist(),
        'diagonal_curvature_ratio': float(curvature.max()/curvature.min()),
        'scaled_newton_trials': rows, 'R_used': False, 'truth_used': False}
    target = Path(args.out); target.parent.mkdir(parents=True, exist_ok=True)
    save(target, result)
    print({'source': args.source, 'gradient_max': float(gradient.abs().max()),
        'raw_min_eigenvalue': float(raw_eigen[0]), 'raw_max_eigenvalue': float(raw_eigen[-1]),
        'scaled_min_eigenvalue': float(standardized_eigen[0]), 'scaled_max_eigenvalue': float(standardized_eigen[-1]),
        'trials': rows}, flush=True)


if __name__ == '__main__': main()
