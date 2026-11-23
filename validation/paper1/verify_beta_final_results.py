"""Check returned states under final source and fit a single-beta control."""
import argparse
import hashlib
from pathlib import Path
import sys
import time
import warnings

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'src'))
import numpy as np
import pandas as pd
import torch
from fast_lcmm import lcmm, FitWarning
from fast_lcmm._state import restore_model, prepare_single
from fast_lcmm._fit import _score_diagnostics
from fast_lcmm._multlcmm import _prepare_multivariate
from software_contract_validation import save


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', required=True)
    parser.add_argument('--input', required=True)
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    root, out = Path(args.root), Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    source = {p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
              for p in sorted((ROOT/'src/fast_lcmm').glob('*.py'))}
    save(out/'CONTEXT.json', {'R_used': False, 'truth_used': False, 'engine_sha256': source,
        'control_input_sha256': hashlib.sha256(Path(args.input).read_bytes()).hexdigest(),
        'single_controls': {'rep': 3, 'maxiter': 80, 'seed': 88717, 'ng': 2,
                            'dtype': 'float64', 'device': 'cpu', 'B': None}})
    rows, probs = [], []
    for name, device in [('final_default_cpu', 'cpu'), ('final_default_gpu', 'cuda'),
                         ('prior_minit_domain_fixed', 'cpu')]:
        result = torch.load(root/name/'K2_result.pt', map_location='cpu', weights_only=False)
        model = restore_model(result, device)
        input_path = (ROOT/'validation/reports/software_contract_20261008_161335/independent_cpu_guard/beta_multlcmm_warn/input.csv'
                      if name.startswith('final_default') else
                      ROOT/'validation/reports/paper1_20261005_112644/parity/mult_linear_beta/input.csv')
        data = pd.read_csv(input_path)[['ID', 'Time', *result.outcomes]]
        tensors = _prepare_multivariate(data, result.fixed_formula, 'ID', '~ 1', torch.device(device),
            tensor_dtype=torch.float64, standardize_y=False)
        call = tuple(tensors[k] for k in ('X', 'Z', 'Y', 'subject_idx', 'N'))
        score = _score_diagnostics(model, call)
        assert abs(score['evaluated_loglik']-result.loglik) < 1e-8
        if result.conv == 1: assert score['score_satisfied']
        posterior = model.posterior_probs(*call).detach().cpu().numpy()
        assert np.isfinite(posterior).all() and np.allclose(posterior.sum(1), 1, atol=1e-10)
        if name.startswith('final_default'): probs.append(posterior)
        row = {'name': name, 'N': result.n_subjects, 'L': result.n_obs,
               'M': len(result.outcomes), 'K': result.ng, 'conv': result.conv,
               'loglik': result.loglik, 'BIC': result.BIC, 'score': score,
               'min_posterior_prop': float(posterior.mean(0).min()),
               'beta_links': result.link_params, 'source_verified': source}
        rows.append(row); save(out/'RESTORED_RESULTS.json', rows)
    cpu, gpu = rows[:2]
    errors = [np.abs(probs[0]-probs[1][:, order]).max() for order in ([0, 1], [1, 0])]
    save(out/'DEVICE_COMPARISON.json', {
        'loglik_abs_difference': abs(cpu['loglik']-gpu['loglik']),
        'posterior_max_abs_difference_after_label_alignment': float(min(errors)),
        'cpu_conv': cpu['conv'], 'gpu_conv': gpu['conv'],
        'both_strictly_converged': cpu['conv'] == gpu['conv'] == 1,
        'limitation': 'This pair is N=60, L=300, M=2, K=2; no large-data throughput or global-optimum claim.'})
    # Remove generated labels and unused outcomes before public fitting.
    data = pd.read_csv(args.input)[['ID', 'Time', 'Y01']]
    begin = time.perf_counter()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always', FitWarning)
        result = lcmm(data, 'Y01 ~ Time + I(Time^2)', 'ID', ng=2,
            mixture='~ Time + I(Time^2)', random='~ 1', link='beta',
            rep=3, maxiter=80, seed=88717, device='cpu', dtype='float64', verbose=False)
    torch.save(result, out/'single_beta_result.pt')
    model, tensors, call = prepare_single(result, data, 'ID', 'cpu')
    score = _score_diagnostics(model, call)
    assert abs(score['evaluated_loglik']-result.loglik) < 1e-8
    if result.conv == 1: assert score['score_satisfied']
    single = {'N': result.n_subjects, 'L': result.n_obs, 'M': 1, 'K': result.ng,
              'loglik': result.loglik, 'BIC': result.BIC, 'conv': result.conv,
              'elapsed_sec': time.perf_counter()-begin, 'score': score,
              'diagnostics': result.fit_diagnostics, 'candidates': result.rep_diagnostics,
              'warnings': [str(w.message) for w in caught]}
    save(out/'SINGLE_BETA_RESULT.json', single)
    print({'restored_states_verified': len(rows), 'single_beta': single['conv'],
           'elapsed_single_sec': single['elapsed_sec']}, flush=True)


if __name__ == '__main__': main()
