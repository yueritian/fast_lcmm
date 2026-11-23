"""Profile an existing FastLCMM state; no R parameters or truth labels."""
import argparse
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'src'))
import numpy as np
import pandas as pd
import torch
from fast_lcmm._multlcmm import CommonLatentProcessLCMM, _prepare_multivariate, _fit_one
from fast_lcmm._fit import _score_diagnostics
from software_contract_validation import save


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', required=True)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--input', required=True)
    args = parser.parse_args()
    out = Path(args.out).resolve(); out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    data = pd.read_csv(args.input)[['ID', 'Time', 'Y_cont1', 'Y_beta']]
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    saved = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    model = CommonLatentProcessLCMM(saved['K'], saved['p'], saved['q'], saved['M'],
        link_names=saved['link_names'], link_kwargs=[{'trainable': True}, {'epsY': .5}]).double().to(device)
    model.load_state_dict(saved['state_dict'])
    for link in model.link_fns:
        if hasattr(link, '_range_fitted'): link._range_fitted = True
    beta = model.link_fns[1]
    raw_old_scale = float(beta._scale().detach())
    # Reconstruct the likelihood's effective parameter under the old engine,
    # rather than interpreting its internally clipped coordinate as beta4.
    with torch.no_grad(): beta.log_beta4.fill_(math.log(max(raw_old_scale, 1e-4)))
    initial_state = deepcopy(model.state_dict())
    tens = _prepare_multivariate(data, 'Y_cont1 + Y_beta ~ Time + I(Time^2)', 'ID', '~ 1',
        torch.device(device), tensor_dtype=torch.float64, standardize_y=False)
    call = tuple(tens[k] for k in ('X', 'Z', 'Y', 'subject_idx', 'N'))
    alpha, shape_b = [float(x.detach()) for x in beta._shape()]
    shift = float(beta.beta3.detach()); scale = float(beta._scale().detach())
    context = {'R_execution': False, 'R_parameters_used': False, 'truth_used': False,
        'checkpoint': str(Path(args.checkpoint).resolve()),
        'checkpoint_sha256': hashlib.sha256(Path(args.checkpoint).read_bytes()).hexdigest(),
        'input_sha256': hashlib.sha256(Path(args.input).read_bytes()).hexdigest(),
        'old_raw_scale': raw_old_scale, 'old_effective_scale': scale,
        'N': int(data.ID.nunique()), 'L': len(data), 'M': 2, 'K': model.K,
        'profile': 'alpha and beta4 times factor; beta constant; (1-beta3) times factor',
        'limitation': 'A path evaluation with nuisance parameters held fixed, not an optimized profile or proof of an infinite-boundary MLE.'}
    save(out/'CONTEXT.json', context)
    rows = []
    for factor in [1., .5, .1, .01, .001]:
        model.load_state_dict(initial_state)
        a = alpha*factor
        with torch.no_grad():
            beta.beta1.fill_(math.log(a/shape_b)); beta.beta2.fill_(-math.log(a+shape_b))
            beta.beta3.fill_(1-(1-shift)*factor); beta.log_beta4.fill_(math.log(scale*factor))
        row = {'factor': factor, 'alpha': a, 'shape_beta': shape_b, 'scale': scale*factor}
        try: row.update(_score_diagnostics(model, call))
        except Exception as error: row['error'] = repr(error)
        rows.append(row); save(out/'PROFILE.json', rows); print(json.dumps(row), flush=True)
    model.load_state_dict(initial_state)
    torch.save({'state_dict': initial_state, 'K': model.K, 'p': model.p, 'q': model.q,
        'M': model.M, 'link_names': model.link_names}, out/'warm_initial.pt')
    begin = time.perf_counter()
    try:
        ll, conv, nit, diagnostic = _fit_one(model, tens, 80, 1e-5, optimizer_strategy='lbfgs')
        result = {'loglik': ll, 'converged': conv, 'niter': nit, 'diagnostics': diagnostic,
                  'independent_score': _score_diagnostics(model, call),
                  'actual_beta_scale': float(beta._scale().detach()),
                  'shapes': [float(x.detach()) for x in beta._shape()]}
    except Exception as error: result = {'error': repr(error)}
    result['elapsed_sec'] = time.perf_counter()-begin
    torch.save({'state_dict': model.state_dict(), 'K': model.K, 'p': model.p, 'q': model.q,
        'M': model.M, 'link_names': model.link_names}, out/'warm_finished.pt')
    save(out/'WARM_RESULT.json', result); print(json.dumps(result), flush=True)


if __name__ == '__main__': main()
