"""Small, separate curvature audit of saved fits; no production code changes."""
from __future__ import annotations
import argparse
import importlib.util
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'validation'))
from run_logged_job import atomic_json, now


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--case', required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--state', required=True)
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cuda')
    args = parser.parse_args()
    import numpy as np
    import pandas as pd
    import torch
    from fast_lcmm import adjusted_rand_index
    from fast_lcmm._fit import _score_diagnostics
    case, out = Path(args.case), Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    name = case.name
    if name.startswith('mult_'):
        from fast_lcmm._multlcmm import CommonLatentProcessLCMM, _prepare_multivariate
        data = pd.read_csv(case / 'input.csv').drop(columns=['generated_class', 'true_class'], errors='ignore')
        tens = _prepare_multivariate(data, 'Y_cont1 + Y_spline ~ Time + I(Time^2)', 'ID', '~ 1',
            torch.device(args.device), tensor_dtype=torch.float64, standardize_y=False)
        model = CommonLatentProcessLCMM(2, tens['n_fixed'], tens['n_random'], 2,
            link_names=['linear', 'splines'], link_kwargs=[{'trainable': True}, {'intnodes': 5, 'node_type': 'quant'}],
            gh_nodes=10).to(device=args.device, dtype=torch.float64)
        model.fit_links(data[['Y_cont1', 'Y_spline']].dropna().to_numpy(np.float64))
        model.load_state_dict(torch.load(args.state, map_location=args.device, weights_only=False)['state_dict'])
        call = (tens['X'], tens['Z'], tens['Y'], tens['subject_idx'], tens['N'])
        identifiers = tens['subjects']
    else:
        from fast_lcmm._state import prepare_single
        spec = importlib.util.spec_from_file_location('n500_single_driver', ROOT / 'validation/benchmarks/synthetic_method_suite/run_fast_lcmm.py')
        driver = importlib.util.module_from_spec(spec); spec.loader.exec_module(driver)
        data = driver.strip_simulation_metadata(driver.prepare_data(case / 'input.csv'))
        result = torch.load(args.state, map_location='cpu', weights_only=False)
        model, tens, call = prepare_single(result, data, 'ID', args.device, torch.float64)
        identifiers = result.subject_ids
    source_ll = -float(model(*call).detach())
    bases = {n: p.detach().clone() for n, p in model.named_parameters()}
    specs, pieces, size = [], [], 0
    for name_param, param in model.named_parameters():
        mask = torch.full(param.shape, param.requires_grad, dtype=torch.bool, device=param.device)
        if name_param == 'pi_logits': mask[-1] = False
        if name_param == 'beta': mask[0, 0] = False
        if name_param == 'chol_D' and name.startswith('mult_'): mask[:] = False
        indices = mask.reshape(-1).nonzero().reshape(-1)
        if not indices.numel(): continue
        specs.append((name_param, indices, size, indices.numel()))
        pieces.append(param.detach().reshape(-1)[indices]); size += indices.numel()
    if size > 64: raise ValueError('Audit parameter limit exceeded')
    flat = torch.cat(pieces).requires_grad_(True)
    def parameters(values):
        params = dict(bases)
        for n, idx, start, count in specs:
            params[n] = bases[n].reshape(-1).scatter(0, idx, values[start:start + count]).reshape(bases[n].shape)
        return params
    def loss(values): return torch.func.functional_call(model, parameters(values), call)
    def apply(values):
        with torch.no_grad():
            for n, value in parameters(values).items(): dict(model.named_parameters())[n].copy_(value)
    def save():
        path = out / 'audited_state.pt'
        with path.with_suffix('.pt.tmp').open('wb') as f:
            torch.save({'state_dict': {n: p.detach().cpu().clone() for n, p in model.state_dict().items()},
                        'source_state': args.state}, f)
            f.flush(); os.fsync(f.fileno())
        os.replace(path.with_suffix('.pt.tmp'), path)
    save()
    started, records, positive = time.perf_counter(), [], False
    stop = ''
    for iteration in range(5):
        value = loss(flat); gradient = torch.autograd.grad(value, flat)[0]
        hessian = torch.autograd.functional.hessian(loss, flat); hessian = (hessian + hessian.T) / 2
        if not bool(torch.isfinite(hessian).all()):
            stop = 'non_finite_information'; break
        eigen = torch.linalg.eigvalsh(hessian)
        positive = bool(eigen[0] > max(1e-10, float(eigen[-1]) * 1e-12))
        row = {'iteration': iteration, 'loglik': -float(value.detach()),
            'max_abs_score': float(gradient.detach().abs().max()), 'positive_information': positive,
            'min_information_eigenvalue': float(eigen[0]), 'elapsed_sec': time.perf_counter() - started}
        records.append(row)
        atomic_json(out / 'progress.json', {'records': records, 'R_execution': False})
        print(json.dumps(row), flush=True)
        if not positive: stop = 'non_positive_information'; break
        if row['max_abs_score'] <= 1e-4: break
        step = torch.linalg.solve(hessian, gradient)
        accepted = False
        rounding = max(1e-10, 64 * torch.finfo(torch.float64).eps * abs(float(value.detach())))
        for rate in (1., .5, .25, .125):
            candidate = (flat - rate * step).detach().requires_grad_(True)
            new_loss = loss(candidate)
            new_gradient = torch.autograd.grad(new_loss, candidate)[0]
            if bool(torch.isfinite(new_loss)) and new_loss <= value + rounding and new_gradient.abs().max() < gradient.abs().max():
                flat = candidate; accepted = True; apply(flat); save(); break
        if not accepted: stop = 'no_score_improvement'; break
    apply(flat); save()
    diag = _score_diagnostics(model, call)
    ll = -float(model(*call).detach())
    reference = pd.read_csv(case / f'{name}_r_postprob.csv')
    with torch.no_grad(): pp = model.posterior_probs(*call).cpu().numpy()
    post = pd.DataFrame(pp, columns=[f'prob_class{k + 1}' for k in range(pp.shape[1])])
    post.insert(0, 'subject_id', identifiers); post.insert(1, 'class', pp.argmax(1) + 1)
    post.to_csv(out / 'postprob.csv', index=False)
    key = 'subject_id' if 'subject_id' in reference.columns else 'ID'
    joined = post.merge(reference[[key, 'class']].rename(columns={key: 'subject_id', 'class': 'r_class'}), on='subject_id', validate='one_to_one')
    if len(joined) != tens['N']: raise ValueError('Incomplete subject match')
    rr = pd.read_csv(case / 'r_summary.csv').iloc[0]
    bic = -2 * ll + int(rr['npm']) * np.log(tens['N'])
    audit = {'finished': now(), 'case': name, 'device': args.device, 'source_state': args.state, 'source_loglik': source_ll,
        'loglik': ll, 'BIC': bic, 'BIC_difference': bic - float(rr['BIC']),
        'ARI_against_R': adjusted_rand_index(joined.r_class.to_numpy(), joined['class'].to_numpy()),
        'score': diag, 'positive_information': positive, 'stop_reason': stop,
        'audit_pass': bool(diag['score_satisfied'] and positive and not stop),
        'free_parameters': size, 'additional_audit_sec': time.perf_counter() - started,
        'records': records, 'R_execution': False, 'production_conv_unchanged': True,
        'interpretation': 'Separate saved-state numerical audit; not a production API convergence result or baseline speed claim'}
    atomic_json(out / 'audit.json', audit)
    print(json.dumps({k: v for k, v in audit.items() if k != 'records'}), flush=True)


if __name__ == '__main__': main()
