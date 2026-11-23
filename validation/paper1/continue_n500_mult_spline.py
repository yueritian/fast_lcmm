"""Continue the saved best n500 spline search; preserve the timed baseline."""
from __future__ import annotations
import argparse
import csv
import hashlib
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
    args = parser.parse_args()
    import numpy as np
    import pandas as pd
    import torch
    from fast_lcmm import adjusted_rand_index
    from fast_lcmm._multlcmm import CommonLatentProcessLCMM, _prepare_multivariate, _lbfgs_loop, _current_ll
    case, out = Path(args.case), Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    events = [json.loads(s) for s in (case / 'start_events.jsonl').read_text(encoding='utf-8').splitlines()]
    selected = max((r for r in events if r['event'] == 'start_finished' and r['K'] == 2), key=lambda r: r['loglik'])
    source = case / 'checkpoints' / f"finished_{selected['ordinal']:03d}.pt"
    data = pd.read_csv(case / 'input.csv').drop(columns=['generated_class', 'true_class'], errors='ignore')
    tensors = _prepare_multivariate(data, 'Y_cont1 + Y_spline ~ Time + I(Time^2)', 'ID', '~ 1',
                                   torch.device('cuda'), tensor_dtype=torch.float64, standardize_y=False)
    model = CommonLatentProcessLCMM(2, tensors['n_fixed'], tensors['n_random'], 2,
        link_names=['linear', 'splines'],
        link_kwargs=[{'trainable': True}, {'intnodes': 5, 'node_type': 'quant'}], gh_nodes=10).to(device='cuda', dtype=torch.float64)
    model.fit_links(data[['Y_cont1', 'Y_spline']].dropna().to_numpy(np.float64))
    model.load_state_dict(torch.load(source, map_location='cuda', weights_only=False)['state_dict'])
    initial = _current_ll(model, tensors)
    if abs(initial - selected['loglik']) > 1e-8:
        raise ValueError('Saved state does not reproduce its logged likelihood')
    def save(name):
        path = out / name
        with path.with_suffix('.pt.tmp').open('wb') as stream:
            torch.save({'state_dict': {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                        'source': str(source)}, stream)
            stream.flush(); os.fsync(stream.fileno())
        os.replace(path.with_suffix('.pt.tmp'), path)
    save('initial.pt')
    atomic_json(out / 'protocol.json', {'started': now(), 'source': str(source),
        'source_sha256': hashlib.sha256(source.read_bytes()).hexdigest(), 'initial_loglik': initial,
        'optimizer': 'existing _lbfgs_loop', 'additional_maxiter': 50, 'tol': 1e-5,
        'R_execution': False, 'baseline_preserved': True, 'new_search': False})
    print(json.dumps({'event': 'continuation_begin', 'initial_loglik': initial}), flush=True)
    started = time.perf_counter()
    ll, conv, niter, error = _lbfgs_loop(model, tensors, 50, 1e-5)
    elapsed = time.perf_counter() - started
    save('finished.pt')
    with torch.no_grad():
        pp = model.posterior_probs(tensors['X'], tensors['Z'], tensors['Y'], tensors['subject_idx'], tensors['N']).cpu().numpy()
    post = pd.DataFrame(pp, columns=['prob_class1', 'prob_class2'])
    post.insert(0, 'subject_id', tensors['subjects']); post.insert(1, 'class', pp.argmax(1) + 1)
    post.to_csv(out / 'postprob.csv', index=False)
    reference = pd.read_csv(case / 'mult_linear_splines_r_postprob.csv')
    key = 'subject_id' if 'subject_id' in reference.columns else 'ID'
    if key not in reference.columns:
        raise ValueError('R posterior has no subject identifier')
    joined = post.merge(reference[[key, 'class']].rename(columns={key: 'subject_id', 'class': 'r_class'}), on='subject_id', validate='one_to_one')
    if len(joined) != tensors['N']:
        raise ValueError('Incomplete subject match')
    rr = pd.read_csv(case / 'r_summary.csv').iloc[0]
    bic = -2 * ll + int(rr['npm']) * np.log(tensors['N'])
    result = {'finished': now(), 'conv': 1 if conv else 2, 'niter': niter,
        'error': error, 'loglik': ll, 'BIC': bic, 'subjects': tensors['N'],
        'additional_fit_sec': elapsed, 'BIC_diff_fast_minus_R': bic - float(rr['BIC']),
        'r_ari': adjusted_rand_index(joined.r_class.to_numpy(), joined['class'].to_numpy()),
        'diagnostics': model._optimization_diagnostics, 'R_execution': False,
        'timing_interpretation': 'additional continuation; not the original matched-budget speed ratio'}
    atomic_json(out / 'result.json', result)
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
