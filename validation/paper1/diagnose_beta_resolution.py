"""Inspect representable beta-location steps at an owned state, without fitting."""
import argparse
from copy import deepcopy
import hashlib
import json
import math
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'src'))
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
    args = parser.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=False)
    def save(name, value):
        path = out/name; temporary = path.with_suffix('.tmp')
        with temporary.open('w', encoding='utf-8') as stream:
            json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.flush(); os.fsync(stream.fileno())
        os.replace(temporary, path)
    torch.set_num_threads(1)
    result = torch.load(args.source, map_location='cpu', weights_only=False)
    model = restore_model(result, 'cpu', torch.float64)
    if result._model_kind != 'multlcmm':
        raise ValueError('This bounded diagnostic currently supports multlcmm states')
    data = pd.read_csv(args.data)
    outcomes, time_col, _, _ = validate_formula(result.fixed_formula, None,
        result.random_formula, data, result.ng)
    data = data[[args.subject, time_col, *outcomes]]
    if len(data)*len(outcomes) > 20_000:
        raise ValueError('Diagnostic scalar-observation budget exceeded')
    tensors = _prepare_multivariate(data, result.fixed_formula, args.subject,
        result.random_formula, torch.device('cpu'), tensor_dtype=torch.float64, standardize_y=False)
    call = tuple(tensors[key] for key in ('X', 'Z', 'Y', 'subject_idx', 'N'))
    original = deepcopy(model.state_dict())
    initial = _score_diagnostics(model, call)
    if abs(initial['evaluated_loglik']-result.loglik) > 1e-8:
        raise ValueError('Saved likelihood did not reproduce; refusing path diagnosis')
    save('CONTEXT.json', {'source': str(Path(args.source).resolve()),
        'source_sha256': hashlib.sha256(Path(args.source).read_bytes()).hexdigest(),
        'data_sha256': hashlib.sha256(Path(args.data).read_bytes()).hexdigest(),
        'engine_sha256': {p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted((ROOT/'src/fast_lcmm').glob('*.py'))},
        'N': tensors['N'], 'L': len(data), 'M': model.M, 'K': model.K,
        'R_used': False, 'truth_used': False, 'fitting_executed': False,
        'limitation': 'Fixed-nuisance representable steps and boundary path; not an optimized profile or proof of absence of a finite MLE.',
        'initial_score': initial})
    probes = []
    try:
        for marker, link in enumerate(model.link_fns):
            if not isinstance(link, BetaLink): continue
            model.load_state_dict(original)
            location = float(link.beta3.detach())
            scale = float(link._scale().detach())
            upward_ulp = math.nextafter(location, math.inf)-location
            downward_ulp = location-math.nextafter(location, -math.inf)
            reference = tensors['Y'][:, marker].median().reshape(1)
            baseline_link = float(link(reference).detach())
            loss = model(*call)
            gradient = torch.autograd.grad(loss, link.beta3, create_graph=True)[0]
            curvature = torch.autograd.grad(gradient.sum(), link.beta3)[0]
            details = {'marker': outcomes[marker], 'beta3': location, 'beta4': scale,
                'beta3_score': float(gradient.detach()), 'beta3_curvature': float(curvature.detach()),
                'upward_ulp': upward_ulp, 'downward_ulp': downward_ulp,
                'upward_latent_step': upward_ulp/scale, 'downward_latent_step': downward_ulp/scale,
                'linearized_score_step': float(curvature.detach())*upward_ulp,
                'ulp_trials': [], 'boundary_trials': []}
            probes.append(details)
            save('PROBES.json', probes)
            for steps in (-8, -4, -2, -1, 0, 1, 2, 4, 8):
                model.load_state_dict(original)
                candidate = location
                for _ in range(abs(steps)):
                    candidate = math.nextafter(candidate, math.inf if steps > 0 else -math.inf)
                with torch.no_grad(): link.beta3.fill_(candidate)
                score = _score_diagnostics(model, call)
                beta3_score = torch.autograd.grad(model(*call), link.beta3)[0]
                row = {'steps': steps, 'beta3': candidate, 'beta3_score': float(beta3_score.detach()), **score}
                details['ulp_trials'].append(row); save('PROBES.json', probes)
                print(json.dumps({'marker': outcomes[marker], 'probe': 'ulp', **row}), flush=True)
            model.load_state_dict(original)
            alpha, shape_beta = [float(value.detach()) for value in link._shape()]
            for factor in (1., .5, .25, .125, .0625):
                model.load_state_dict(original)
                with torch.no_grad():
                    a = alpha*factor
                    link.beta1.fill_(math.log(a/shape_beta))
                    link.beta2.fill_(-math.log(a+shape_beta))
                    link.log_beta4.fill_(math.log(scale*factor))
                    lower, tail = link._beta_tail(link._rescale(reference), *link._shape())
                    centered = link._scale()*baseline_link
                    link.beta3.copy_(torch.where(lower, tail-centered, 1-(tail+centered)).reshape_as(link.beta3))
                row = {'factor': factor, 'alpha': a, 'shape_beta': shape_beta,
                    'beta4': float(link._scale().detach()),
                    'median_link_change': float(link(reference).detach())-baseline_link,
                    **_score_diagnostics(model, call)}
                details['boundary_trials'].append(row); save('PROBES.json', probes)
                print(json.dumps({'marker': outcomes[marker], 'probe': 'fixed_nuisance_boundary', **row}), flush=True)
    finally:
        model.load_state_dict(original)
        save('RESTORED_SCORE.json', _score_diagnostics(model, call))


if __name__ == '__main__': main()
