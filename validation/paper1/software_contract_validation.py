"""Independent software checks with fixed budgets, atomic results, and no R."""
from __future__ import annotations
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time
import warnings

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'src'))
import numpy as np
import pandas as pd
import torch
from fast_lcmm import hlme, lcmm, multlcmm, FitWarning
from fast_lcmm._fit import _score_diagnostics
from fast_lcmm._multlcmm import _prepare_multivariate
from fast_lcmm._state import restore_model, prepare_single


def clean(value):
    if isinstance(value, dict): return {k: clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)): return [clean(v) for v in value]
    if isinstance(value, np.generic): return clean(value.item())
    if isinstance(value, float) and not math.isfinite(value): return None
    return value


def save(path, value):
    tmp = path.with_suffix(path.suffix+'.tmp')
    with tmp.open('w', encoding='utf-8') as stream:
        json.dump(clean(value), stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.flush(); os.fsync(stream.fileno())
    os.replace(tmp, path)


def input_data(name):
    # Truth is deliberately absent from the fitting table. These seeds and
    # sample sizes differ from the manuscript's truth-recovery benchmarks.
    cases = {'balanced': (100, 6, 2., 88391), 'overlap': (80, 4, .35, 88393),
             'rare': (240, 6, 5., 88397), 'beta': (60, 5, 1.5, 88403)}
    n, t, separation, seed = cases[name]
    rng = np.random.default_rng(seed)
    labels = np.zeros(n)
    labels[:2 if name == 'rare' else n//2] = 1
    rng.shuffle(labels)
    time_values = np.tile(np.linspace(0, 1, t), n)
    latent = np.repeat(separation*labels+rng.normal(0, .6, n), t) + .7*time_values
    y1 = 1.2+.9*latent+rng.normal(0, .35, n*t)
    y2 = -.4+1.3*latent+rng.normal(0, .45, n*t)
    if name == 'beta': y2 = 100/(1+np.exp(-y2))
    return pd.DataFrame({'ID': np.repeat(np.arange(n), t), 'Time': time_values, 'Y': y1, 'Y2': y2})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', required=True)
    parser.add_argument('--device', choices=['cpu', 'cuda'], required=True)
    args = parser.parse_args()
    out = Path(args.out).resolve(); out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    if args.device == 'cuda' and not torch.cuda.is_available():
        save(out/'RESULTS.json', {'state': 'skipped_no_cuda'}); return
    source = {p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
              for p in sorted((ROOT/'src/fast_lcmm').glob('*.py'))}
    save(out/'CONTEXT.json', {'R_execution': False, 'truth_used_for_fitting': False,
        'device': args.device, 'source_sha256': source, 'threads': 1,
        'controls': {'ng': 2, 'rep': 3, 'maxiter': 80, 'seed': 88409, 'dtype': 'float64'}})
    rows = []
    specs = [(name, 'multlcmm', policy) for name in ['balanced', 'overlap', 'rare', 'beta']
             for policy in (['warn', 'filter'] if name == 'rare' else ['warn'])]
    specs += [('balanced', 'hlme', 'warn'), ('balanced', 'lcmm', 'warn')]
    for name, kind, policy in specs:
        case = out/f'{name}_{kind}_{policy}'; case.mkdir()
        data = input_data(name); data.to_csv(case/'input.csv', index=False)
        row = {'scenario': name, 'model': kind, 'class_support_policy': policy,
               'N': data.ID.nunique(), 'L': len(data), 'M': 2 if kind == 'multlcmm' else 1,
               'K': 2, 'state': 'running'}
        rows.append(row); save(out/'RESULTS.json', {'state': 'running', 'cases': rows})
        print(json.dumps(row), flush=True)
        begin = time.perf_counter()
        if args.device == 'cuda': torch.cuda.reset_peak_memory_stats()
        try:
            with warnings.catch_warnings(record=True) as captured:
                warnings.simplefilter('always', FitWarning)
                kwargs = dict(ng=2, mixture='~ Time', random='~ 1', rep=3, maxiter=80,
                              seed=88409, device=args.device, dtype='float64', verbose=False,
                              class_support_policy=policy)
                if kind == 'multlcmm':
                    result = multlcmm(data, 'Y + Y2 ~ Time', 'ID',
                        link=['linear', 'beta'] if name == 'beta' else 'linear', **kwargs)
                    model = restore_model(result, args.device)
                    tens = _prepare_multivariate(data, result.fixed_formula, 'ID', '~ 1',
                        torch.device(args.device), tensor_dtype=torch.float64, standardize_y=False)
                    call = tuple(tens[k] for k in ('X', 'Z', 'Y', 'subject_idx', 'N'))
                else:
                    result = {'hlme': hlme, 'lcmm': lcmm}[kind](data, 'Y ~ Time', 'ID', **kwargs)
                    model, tens, call = prepare_single(result, data, 'ID', args.device)
            tmp = case/'fitted_result.tmp'
            with tmp.open('wb') as stream:
                torch.save(result, stream); stream.flush(); os.fsync(stream.fileno())
            os.replace(tmp, case/'fitted_result.pt')
            result.pprob.to_csv(case/'postprob.csv', index=False)
            save(case/'candidate_diagnostics.json', result.rep_diagnostics)
            score = _score_diagnostics(model, call)
            pp = result.pprob.filter(like='prob_class').to_numpy()
            assert np.isfinite(pp).all() and np.allclose(pp.sum(1), 1, atol=1e-10)
            assert bool(result.conv == 1) == bool(result.fit_diagnostics['numerically_converged'])
            if result.conv == 1: assert score['score_satisfied']
            expected = -float(model(*call).detach())
            if kind == 'hlme': expected -= len(data)*math.log(result._y_std)
            assert abs(expected-result.loglik) < 1e-8
            row.update(state='completed', loglik=result.loglik, BIC=result.BIC, conv=result.conv,
                diagnostics=result.fit_diagnostics, independently_evaluated_score=score,
                warnings=[str(w.message) for w in captured])
        except Exception as error:
            row.update(state='failed', error=repr(error))
            if hasattr(error, 'candidate_diagnostics'):
                save(case/'candidate_diagnostics.json', error.candidate_diagnostics)
        row['elapsed_sec'] = time.perf_counter()-begin
        row['gpu_peak_allocated_bytes'] = torch.cuda.max_memory_allocated() if args.device == 'cuda' else 0
        save(case/'RESULT.json', row); save(out/'RESULTS.json', {'state': 'running', 'cases': rows})
        print(json.dumps(clean(row)), flush=True)
    save(out/'RESULTS.json', {'state': 'completed', 'cases': rows,
        'completed': sum(r['state'] == 'completed' for r in rows),
        'strictly_converged': sum(r.get('conv') == 1 for r in rows),
        'failed': sum(r['state'] == 'failed' for r in rows)})
    if any(r['state'] == 'failed' for r in rows): raise SystemExit(1)


if __name__ == '__main__': main()
