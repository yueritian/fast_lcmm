"""Re-evaluate saved validation fits under the current engine without refitting."""
import argparse
import hashlib
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'src'))
import numpy as np
import pandas as pd
import torch
from fast_lcmm._fit import _score_diagnostics
from fast_lcmm._state import restore_model, prepare_single
from fast_lcmm._multlcmm import _prepare_multivariate
from software_contract_validation import save


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', required=True)
    args = parser.parse_args()
    root = Path(args.input).resolve()
    torch.set_num_threads(1)
    rows = []
    for path in sorted(root.glob('*/fitted_result.pt')):
        result = torch.load(path, map_location='cpu', weights_only=False)
        data = pd.read_csv(path.parent/'input.csv')
        if result._model_kind == 'multlcmm':
            model = restore_model(result, 'cpu')
            tens = _prepare_multivariate(data, result.fixed_formula, 'ID', '~ 1',
                torch.device('cpu'), tensor_dtype=torch.float64, standardize_y=False)
            call = tuple(tens[k] for k in ('X', 'Z', 'Y', 'subject_idx', 'N'))
        else: model, tens, call = prepare_single(result, data, 'ID', 'cpu')
        score = _score_diagnostics(model, call)
        ll = score['evaluated_loglik']
        if result._model_kind == 'hlme': ll -= len(data)*math.log(result._y_std)
        assert abs(ll-result.loglik) < 1e-8
        convergence_still_valid = bool(result.conv != 1 or score['score_satisfied'])
        pp = model.posterior_probs(*call).detach().numpy()
        np.testing.assert_allclose(pp, result.pprob.filter(like='prob_class'), atol=1e-8, rtol=1e-8)
        rows.append({'case': path.parent.name, 'saved_conv': result.conv,
            'current_score': score, 'loglik_delta': ll-result.loglik,
            'passed': convergence_still_valid,
            'requires_refit_or_status_review': not convergence_still_valid})
        save(root/'CURRENT_SOURCE_RECHECK.json', {'refit': False, 'checks': rows,
            'source_sha256': {p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                for p in sorted((ROOT/'src/fast_lcmm').glob('*.py'))}})
    print(f'{len(rows)} saved fits rechecked without refitting.', flush=True)
    if any(not row['passed'] for row in rows): raise SystemExit(1)


if __name__ == '__main__': main()
