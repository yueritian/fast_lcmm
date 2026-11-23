"""Verify the current evaluator on an owned fit, without any optimization."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
import mpmath as mp
import pandas as pd
import torch
from fast_lcmm._fit import _score_diagnostics
from fast_lcmm._link import BetaLink
from fast_lcmm._multlcmm import _prepare_multivariate
from fast_lcmm._spec import validate_formula
from fast_lcmm._state import restore_model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', required=True)
    parser.add_argument('--data', required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--subject', default='ID')
    parser.add_argument('--devices', nargs='+', default=['cpu'])
    parser.add_argument('--verify-information', action='store_true')
    parser.add_argument('--tol', type=float, default=1e-5)
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)

    def save(name, value):
        path = out / name
        temporary = path.with_suffix('.tmp')
        with temporary.open('w', encoding='utf-8') as stream:
            json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)

    torch.set_num_threads(1)
    mp.mp.dps = 90
    result = torch.load(args.source, map_location='cpu', weights_only=False)
    data = pd.read_csv(args.data)
    outcomes, time_col, _, _ = validate_formula(
        result.fixed_formula, None, result.random_formula, data, result.ng)
    data = data[[args.subject, time_col, *outcomes]]
    context = {
        'fitting_executed': False, 'R_used': False, 'truth_used': False,
        'reference_use': '90-digit same-parameter arithmetic; never used to optimize or choose a fit',
        'source_sha256': hashlib.sha256(Path(args.source).read_bytes()).hexdigest(),
        'input_sha256': hashlib.sha256(Path(args.data).read_bytes()).hexdigest(),
        'engine_sha256': {
            p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted((ROOT / 'src/fast_lcmm').glob('*.py'))},
        'saved_loglik': result.loglik, 'saved_conv': result.conv,
        'N': result.n_subjects, 'L': result.n_obs, 'M': len(outcomes), 'K': result.ng,
        'verify_information_on_cpu':args.verify_information,'information_tol':args.tol,
    }
    save('CONTEXT.json', context)
    evaluations, posteriors, comparisons = {}, {}, {}
    for device in args.devices:
        if device.startswith('cuda') and not torch.cuda.is_available():
            raise RuntimeError('Requested CUDA verification is unavailable')
        if device.startswith('cuda'):
            torch.cuda.reset_peak_memory_stats(device)
        model = restore_model(result, device, torch.float64)
        tensors = _prepare_multivariate(
            data, result.fixed_formula, args.subject, result.random_formula,
            torch.device(device), tensor_dtype=torch.float64, standardize_y=False)
        if tensors['time_scale'] != result._time_scale:
            raise ValueError('Saved and input time scales differ; this diagnostic requires the original input')
        call = tuple(tensors[k] for k in ('X', 'Z', 'Y', 'subject_idx', 'N'))
        score = _score_diagnostics(model, call)
        information=None
        if args.verify_information and device=='cpu':
            from fast_lcmm._beta_optimizer import BetaCoordinates,_beta_curvature_direction
            coordinates=BetaCoordinates(model,tensors)
            work=tensors['Y'].numel()*coordinates.size**2
            if not coordinates.allowed or work>20_000_000:
                raise ValueError('Information verification exceeds the bounded curvature budget')
            origin_parameters=coordinates.parameters(coordinates.initial)
            if not all(torch.equal(origin_parameters[name],p.detach()) for name,p in model.named_parameters()):
                raise AssertionError('Information origin differs from saved canonical parameters')
            flat=coordinates.initial.detach().requires_grad_(True)
            value=coordinates.objective(flat)
            gradient=torch.autograd.grad(value,flat)[0]
            hessian=torch.autograd.functional.hessian(coordinates.objective,flat)
            hessian=(hessian+hessian.T)/2
            direction,information=_beta_curvature_direction(hessian,gradient)
            gain=max(0.,float((gradient*direction).sum().detach())*.5)
            information.update(actual_origin_exact=True,predicted_remaining_loglik_gain=gain,
                tol=args.tol,certification_passed=bool(information['positive_information']
                    and score['score_satisfied'] and gain<=args.tol))
            del coordinates,flat,value,gradient,hessian,direction
        with torch.no_grad():
            posterior = model.posterior_probs(*call).cpu()
            if not bool(torch.isfinite(posterior).all()):
                raise FloatingPointError('Non-finite restored posterior')
            rows = []
            for marker, link in enumerate(model.link_fns):
                if not isinstance(link, BetaLink):
                    continue
                observed = tensors['Y'][:, marker].sort().values
                indices = torch.linspace(0, observed.numel()-1, 15, device=device).long()
                observed = observed[indices]
                z = link._rescale(observed)
                alpha, beta = link._shape()
                actual = link(observed)
                for value, fitted in zip(z, actual):
                    reference = (
                        mp.betainc(float(alpha), float(beta), 0, float(value), regularized=True)
                        - mp.mpf(float(link.beta3))) / mp.mpf(float(link._scale()))
                    rows.append({'marker': outcomes[marker], 'z': float(value),
                                 'actual': float(fitted), 'reference': float(reference),
                                 'absolute_error': float(abs(mp.mpf(float(fitted))-reference))})
        evaluations[device] = {
            'score': score, 'saved_loglik_difference': score['evaluated_loglik']-result.loglik,
            'saved_convergence_still_certified': result.conv == 1 and score['score_satisfied']
                and (information is None or information['certification_passed']),
            'information_verification':information,
            'link_reference_rows': rows,
            'maximum_link_absolute_error': max((row['absolute_error'] for row in rows), default=0.),
            'gpu_peak_allocated_bytes': torch.cuda.max_memory_allocated(device)
            if device.startswith('cuda') else 0,
        }
        posteriors[device] = posterior
        save('EVALUATIONS.json', evaluations)
        del model, tensors, call, posterior
    baseline = args.devices[0]
    for device in args.devices[1:]:
        comparisons[device] = {
            'baseline': baseline,
            'loglik_absolute_difference': abs(evaluations[device]['score']['evaluated_loglik']
                                             - evaluations[baseline]['score']['evaluated_loglik']),
            'posterior_max_absolute_difference': float((posteriors[device]-posteriors[baseline]).abs().max()),
            'score_absolute_difference': abs(evaluations[device]['score']['max_abs_score']
                                             - evaluations[baseline]['score']['max_abs_score']),
        }
    payload = {'context': context, 'evaluations': evaluations, 'device_comparisons': comparisons}
    save('RESULT.json', payload)
    print(json.dumps({'evaluations': {
        device: {k: v for k, v in item.items() if k != 'link_reference_rows'}
        for device, item in evaluations.items()}, 'device_comparisons': comparisons}), flush=True)


if __name__ == '__main__':
    main()
