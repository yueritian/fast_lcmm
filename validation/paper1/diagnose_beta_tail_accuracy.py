"""Verify a generic smaller-tail evaluation against high precision, never fit."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'src'))
import mpmath as mp
import numpy as np
import pandas as pd
import torch
from fast_lcmm._link import BetaLink
from fast_lcmm._state import restore_model
from fast_lcmm._spec import validate_formula
from fast_lcmm._multlcmm import _prepare_multivariate
from fast_lcmm._fit import _score_diagnostics


original_tail = BetaLink._beta_tail


def small_shape_complement(z, a, b):
    """1-I_z(a,b) from a stable logarithmic hypergeometric representation."""
    # DLMF 8.17.7; logGamma(b+a)-logGamma(b)-logGamma(1+a)
    # equals a times the integral of psi(b+a*t)-psi(1+a*t), 0<=t<=1.
    nodes, weights = np.polynomial.legendre.leggauss(16)
    nodes = torch.as_tensor((nodes+1)/2, dtype=z.dtype, device=z.device)
    weights = torch.as_tensor(weights/2, dtype=z.dtype, device=z.device)
    gamma_term = a*((torch.digamma(b[..., None]+a[..., None]*nodes)
                     -torch.digamma(1+a[..., None]*nodes))*weights).sum(-1)
    coefficient = torch.ones_like(z); series = torch.zeros_like(z)
    for n in range(1, 129):
        coefficient = coefficient*(n-b)*z/n
        term = coefficient/(a+n)
        series = series+term
        if n >= 8 and bool(((term.detach().abs() <= 2e-15*(1+series.detach().abs()))
                           & (z.detach().pow(n) <= 2e-15)).all()):
            break
    else:
        raise FloatingPointError('Small-shape beta series did not converge')
    log_cdf = a*torch.log(z)+gamma_term+torch.log1p(a*series)
    return -torch.expm1(log_cdf)


def smaller_tail(self, z, alpha, beta):
    lower, tail = original_tail(self, z, alpha, beta)
    switch = tail.detach() > .5
    if bool(switch.any()):
        a, b, value = torch.broadcast_tensors(alpha, beta, z)
        argument = torch.where(lower, value, 1-value)
        first = torch.where(lower, a, b)
        second = torch.where(lower, b, a)
        q, aa, bb = argument[switch], first[switch], second[switch]
        series_region = (aa <= .1) & (aa <= bb) & (q <= .5) & (bb*q <= 1.)
        replacement = torch.empty_like(q)
        if bool(series_region.any()):
            replacement = replacement.masked_scatter(series_region,
                small_shape_complement(q[series_region], aa[series_region], bb[series_region]))
        if bool((~series_region).any()):
            other = ~series_region
            replacement = replacement.masked_scatter(other,
                self._beta_lower_cdf(1-q[other], bb[other], aa[other]))
        tail = tail.masked_scatter(switch, replacement)
        lower = torch.logical_xor(lower, switch)
    return lower, tail


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', required=True)
    parser.add_argument('--data', required=True)
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=False)
    def save(name, value):
        path = out/name; temporary = path.with_suffix('.tmp')
        with temporary.open('w', encoding='utf-8') as stream:
            json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.flush(); os.fsync(stream.fileno())
        os.replace(temporary, path)
    torch.set_num_threads(1); mp.mp.dps = 90
    saved = torch.load(args.source, map_location='cpu', weights_only=False)
    model = restore_model(saved, 'cpu', torch.float64)
    data = pd.read_csv(args.data)
    outcomes, time_col, _, _ = validate_formula(saved.fixed_formula, None, saved.random_formula, data, saved.ng)
    data = data[['ID', time_col, *outcomes]]
    tensors = _prepare_multivariate(data, saved.fixed_formula, 'ID', saved.random_formula,
        torch.device('cpu'), tensor_dtype=torch.float64, standardize_y=False)
    call = tuple(tensors[k] for k in ('X', 'Z', 'Y', 'subject_idx', 'N'))
    initial = _score_diagnostics(model, call)
    save('CONTEXT.json', {'R_used': False, 'truth_used': False, 'fitting_executed': False,
        'reference_use': 'mpmath90-digit arithmetic only verifies the same fixed mathematical parameters; not used to optimize or choose fits.',
        'source_sha256': hashlib.sha256(Path(args.source).read_bytes()).hexdigest(),
        'input_sha256': hashlib.sha256(Path(args.data).read_bytes()).hexdigest(),
        'engine_sha256': {p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted((ROOT/'src/fast_lcmm').glob('*.py'))},
        'N': tensors['N'], 'L': len(data), 'M': model.M, 'K': model.K, 'initial_score': initial})
    grid = []
    link = BetaLink().double()
    for a, b in [(1e-8, 1.), (1., 1e-8), (.1, .7), (2., 5.), (50., 3.), (3., 50.)]:
        for z in [.001, .1, .25, .5, .75, .9, .999]:
            values = [torch.tensor(value, dtype=torch.float64) for value in (z, a, b)]
            row = {'alpha': a, 'beta': b, 'z': z}
            try:
                lower, tail = smaller_tail(link, *values)
                reference = mp.betainc(a, b, 0, z, regularized=True)
                selected_reference = (reference if bool(lower) else
                    mp.betainc(b, a, 0, 1-mp.mpf(z), regularized=True))
                row.update(smaller_tail=float(tail), lower=bool(lower),
                    tail_absolute_error=float(abs(mp.mpf(float(tail))-selected_reference)),
                    tail_relative_error=float(abs(mp.mpf(float(tail))-selected_reference)/selected_reference))
            except Exception as error: row['error'] = repr(error)
            grid.append(row); save('GRID.json', grid)
    comparisons = []
    for marker, link in enumerate(model.link_fns):
        if not isinstance(link, BetaLink): continue
        observed = tensors['Y'][:, marker]
        indices = torch.linspace(0, observed.numel()-1, 15).long()
        observed = observed.sort().values[indices]
        z = link._rescale(observed)
        alpha, beta = link._shape()
        before = link(observed).detach()
        BetaLink._beta_tail = smaller_tail
        try: after = link(observed).detach()
        finally: BetaLink._beta_tail = original_tail
        reference = [float((mp.betainc(float(alpha.detach()), float(beta.detach()), 0, float(value), regularized=True)
                          -mp.mpf(float(link.beta3.detach())))/mp.mpf(float(link._scale().detach()))) for value in z]
        rows = [{'z': float(value), 'before': float(old), 'after': float(new), 'reference': target,
                 'before_absolute_error': abs(float(old)-target), 'after_absolute_error': abs(float(new)-target)}
                for value, old, new, target in zip(z, before, after, reference)]
        comparisons.append({'marker': outcomes[marker], 'rows': rows,
            'maximum_before_error': max(row['before_absolute_error'] for row in rows),
            'maximum_after_error': max(row['after_absolute_error'] for row in rows)})
        save('LINK_COMPARISON.json', comparisons)
    BetaLink._beta_tail = smaller_tail
    try: alternative_score = _score_diagnostics(model, call)
    finally: BetaLink._beta_tail = original_tail
    result = {'original_score': initial, 'alternative_score': alternative_score,
        'grid_failures': [row for row in grid if 'error' in row],
        'maximum_grid_relative_error': max(row.get('tail_relative_error', 0.) for row in grid),
        'link_comparison': comparisons, 'R_used': False, 'truth_used': False,
        'fitting_executed': False, 'production_code_changed': False}
    save('RESULT.json', result)
    print(json.dumps({'original_score': initial, 'alternative_score': alternative_score,
        'grid_failures': result['grid_failures'], 'maximum_grid_relative_error': result['maximum_grid_relative_error'],
        'link_errors': [{key: value for key, value in row.items() if key != 'rows'} for row in comparisons]}), flush=True)


if __name__ == '__main__': main()
