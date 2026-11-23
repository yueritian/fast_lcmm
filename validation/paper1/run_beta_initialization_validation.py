"""Validate existing data-based starts without truth or reference outputs."""
import argparse
import hashlib
from pathlib import Path
import sys
import os
import time
import warnings

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'src'))
import pandas as pd
import torch
from fast_lcmm import multlcmm, FitWarning
from fast_lcmm._state import restore_model
from fast_lcmm._fit import _score_diagnostics
from fast_lcmm._multlcmm import _prepare_multivariate
from software_contract_validation import save


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', required=True)
    parser.add_argument('--fixed', required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--beta-start-jitter', choices=['canonical', 'median'], default='canonical')
    args = parser.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    if args.device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA verification requested but unavailable')
    data = pd.read_csv(args.input)
    outcomes = [x.strip() for x in args.fixed.split('~')[0].split('+')]
    data = data[['ID', 'Time', *outcomes]]
    save(out/'CONTEXT.json', {'R_used': False, 'truth_used': False,
        'input_sha256': hashlib.sha256(Path(args.input).read_bytes()).hexdigest(),
        'source_sha256': {p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted((ROOT/'src/fast_lcmm').glob('*.py'))},
        'controls': {'maxiter': 80, 'rep': 5, 'seed': 88691, 'device': args.device, 'dtype': 'float64',
                     'beta_start_jitter': args.beta_start_jitter},
        'initialization': 'existing B=ng1 data-based strategy cycle, without new initialization code'})
    begin = time.perf_counter()
    for k in (1, 2):
        iteration_begin = time.perf_counter()
        if args.device == 'cuda': torch.cuda.reset_peak_memory_stats()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always', FitWarning)
            result = multlcmm(data, args.fixed, 'ID', ng=k, mixture='~ '+args.fixed.split('~')[1],
                random='~ 1', link=['linear', 'beta'], rep=1 if k == 1 else 5, maxiter=80,
                B=None if k == 1 else initial, dtype='float64', device=args.device, seed=88691, verbose=False,
                beta_start_jitter=args.beta_start_jitter)
        path = out/f'K{k}_result.pt'; temporary = path.with_suffix('.tmp')
        with temporary.open('wb') as stream:
            torch.save(result, stream); stream.flush(); os.fsync(stream.fileno())
        os.replace(temporary, path)
        result.pprob.to_csv(out/f'K{k}_postprob.csv', index=False)
        model = restore_model(result, args.device)
        tensors = _prepare_multivariate(data, args.fixed, 'ID', '~ 1', torch.device(args.device),
            tensor_dtype=torch.float64, standardize_y=False)
        call = tuple(tensors[key] for key in ('X', 'Z', 'Y', 'subject_idx', 'N'))
        independently_evaluated_score = _score_diagnostics(model, call)
        assert abs(independently_evaluated_score['evaluated_loglik']-result.loglik) < 1e-8
        if result.conv == 1: assert independently_evaluated_score['score_satisfied']
        assert bool(torch.isfinite(model.posterior_probs(*call)).all())
        save(out/f'K{k}_RESULT.json', {'loglik': result.loglik, 'BIC': result.BIC,
            'N': result.n_subjects, 'L': result.n_obs, 'M': len(result.outcomes), 'K': k,
            'device': str(model.beta.device), 'dtype': str(model.beta.dtype),
            'independently_evaluated_score': independently_evaluated_score,
            'elapsed_this_K_sec': time.perf_counter()-iteration_begin,
            'gpu_peak_allocated_bytes': torch.cuda.max_memory_allocated() if args.device == 'cuda' else 0,
            'conv': result.conv, 'diagnostics': result.fit_diagnostics,
            'candidate_diagnostics': result.rep_diagnostics, 'optimization_notes': result.optimization_notes,
            'elapsed_from_begin': time.perf_counter()-begin,
            'warnings': [str(w.message) for w in caught]})
        print({'K': k, 'loglik': result.loglik, 'conv': result.conv, 'status': result.fit_status,
            'min_posterior_prop': result.fit_diagnostics['selected_min_posterior_class_prop'],
            'elapsed': time.perf_counter()-begin}, flush=True)
        if k == 1: initial = result


if __name__ == '__main__': main()
