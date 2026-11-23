"""Verify the integrated stage on four saved endpoints without restarting search."""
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
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    import numpy as np
    import pandas as pd
    import torch
    from fast_lcmm import adjusted_rand_index
    from fast_lcmm._stationarity import polish_stationarity
    from fast_lcmm._state import prepare_single
    from fast_lcmm._multlcmm import CommonLatentProcessLCMM, _prepare_multivariate
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    original = ROOT / 'validation/reports/paper1_n500_20261005'
    logged = ROOT / 'validation/reports/paper1_n500_logged_20261005'
    spec = importlib.util.spec_from_file_location('saved_single_driver', ROOT / 'validation/benchmarks/synthetic_method_suite/run_fast_lcmm.py')
    driver = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(driver)
    records = []
    for name in ['mult_linear_splines', 'lcmm_linear', 'lcmm_beta', 'lcmm_splines']:
        case_out = out / name
        case_out.mkdir(exist_ok=False)
        if name.startswith('mult_'):
            case = original / 'cases' / name
            state_path = original / 'continuation' / name / 'finished.pt'
            data = driver.strip_simulation_metadata(pd.read_csv(case / 'input.csv'))
            tens = _prepare_multivariate(data, 'Y_cont1 + Y_spline ~ Time + I(Time^2)', 'ID', '~ 1',
                torch.device('cpu'), tensor_dtype=torch.float64, standardize_y=False)
            model = CommonLatentProcessLCMM(2, tens['n_fixed'], tens['n_random'], 2,
                link_names=['linear', 'splines'], link_kwargs=[{'trainable': True}, {'intnodes': 5, 'node_type': 'quant'}],
                gh_nodes=10).double()
            model.fit_links(data[['Y_cont1', 'Y_spline']].dropna().to_numpy(np.float64))
            model.load_state_dict(torch.load(state_path, map_location='cpu', weights_only=False)['state_dict'])
            call = (tens['X'], tens['Z'], tens['Y'], tens['subject_idx'], tens['N'])
            identifiers = tens['subjects']
        else:
            case = logged / 'cases' / name
            state_path = case / 'fitted_result_02_K2.pt'
            result = torch.load(state_path, map_location='cpu', weights_only=False)
            data = driver.strip_simulation_metadata(driver.prepare_data(case / 'input.csv'))
            model, tens, call = prepare_single(result, data, 'ID', 'cpu', torch.float64)
            identifiers = result.subject_ids
        started = time.perf_counter()
        precision = polish_stationarity(model, tens, 1e-5)
        elapsed = time.perf_counter() - started
        if precision is None or 'loglik' not in precision:
            raise ValueError(f'Integrated stage not applicable: {name}')
        atomic_json(case_out / 'precision.json', precision)
        with (case_out / 'state.pt.tmp').open('wb') as f:
            torch.save({'state_dict': {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                        'source_state': str(state_path)}, f)
            f.flush(); os.fsync(f.fileno())
        os.replace(case_out / 'state.pt.tmp', case_out / 'state.pt')
        with torch.no_grad(): pp = model.posterior_probs(*call).numpy()
        post = pd.DataFrame({'ID': identifiers, 'fast_class': pp.argmax(1) + 1})
        reference = pd.read_csv(case / f'{name}_r_postprob.csv')
        key = 'subject_id' if 'subject_id' in reference.columns else 'ID'
        joined = post.merge(reference[[key, 'class']].rename(columns={key: 'ID'}), on='ID', validate='one_to_one')
        if len(joined) != tens['N']: raise ValueError('Incomplete posterior match')
        rr = pd.read_csv(case / 'r_summary.csv').iloc[0]
        bic = -2 * precision['loglik'] + int(rr['npm']) * np.log(tens['N'])
        ari = adjusted_rand_index(joined['class'].to_numpy(), joined.fast_class.to_numpy())
        row = {'case': name, 'subjects': tens['N'], 'K': 2, 'markers': 2 if name.startswith('mult_') else 1,
            'stage_converged': precision['converged'], 'BIC_difference': bic - float(rr['BIC']),
            'ARI_against_R': ari, 'elapsed_sec': elapsed,
            'pass': bool(precision['converged'] and abs(bic - float(rr['BIC'])) < .001 and ari == 1),
            'R_execution': False, 'full_search_restarted': False,
            'scope': 'Integrated production stage applied to saved endpoint; not an end-to-end API timing benchmark'}
        records.append(row)
        atomic_json(out / 'progress.json', records)
        print(json.dumps(row), flush=True)
    atomic_json(out / 'completed.json', {'finished': now(), 'results': records,
        'pass_count': sum(r['pass'] for r in records), 'R_execution': False})
    return 0 if all(r['pass'] for r in records) else 1


if __name__ == '__main__': raise SystemExit(main())
