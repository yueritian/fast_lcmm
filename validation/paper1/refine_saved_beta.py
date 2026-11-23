"""Apply the general beta refinement to an owned state with durable output."""
import argparse
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'src'))
import torch
import pandas as pd
from fast_lcmm._state import restore_model
from fast_lcmm._fit import _score_diagnostics
from fast_lcmm._multlcmm import CommonLatentProcessLCMM, _prepare_multivariate
from fast_lcmm._stationarity import polish_stationarity
from software_contract_validation import save


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', required=True)
    parser.add_argument('--data', required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--device', default='cpu')
    args = parser.parse_args()
    torch.set_num_threads(1)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=False)
    loaded = torch.load(args.source, map_location='cpu', weights_only=False)
    data = pd.read_csv(args.data)
    if isinstance(loaded, dict):
        model = CommonLatentProcessLCMM(loaded['K'], loaded['p'], loaded['q'], loaded['M'],
            link_names=loaded['link_names'], link_kwargs=[{'trainable': True}, {'epsY': .5}]).double().to(args.device)
        model.load_state_dict(loaded['state_dict'])
        for link in model.link_fns:
            if hasattr(link, '_range_fitted'): link._range_fitted = True
        fixed = 'Y_cont1 + Y_beta ~ Time + I(Time^2)'
    else:
        model = restore_model(loaded, args.device); fixed = loaded.fixed_formula
    tensors = _prepare_multivariate(data, fixed, 'ID', '~ 1', torch.device(args.device),
        tensor_dtype=torch.float64, standardize_y=False)
    call = tuple(tensors[k] for k in ('X', 'Z', 'Y', 'subject_idx', 'N'))
    initial = _score_diagnostics(model, call)
    save(out/'INITIAL.json', initial)
    torch.save(model.state_dict(), out/'initial.pt')
    begin = time.perf_counter()
    try:
        result = polish_stationarity(model, tensors, 1e-5)
        score = _score_diagnostics(model, call)
        result.update(elapsed_sec=time.perf_counter()-begin, independent_score=score,
            original_loglik=initial['evaluated_loglik'],
            beta_scales=[float(link._scale().detach()) for link in model.link_fns],
            posterior_min_class_prop=float(model.posterior_probs(*call).mean(0).min()),
            R_used=False, truth_used=False)
        assert result['loglik'] >= initial['evaluated_loglik']-1e-8
        if result['converged']: assert score['score_satisfied']
        save(out/'RESULT.json', result)
    except Exception as error:
        save(out/'ERROR.json', {'error': repr(error), 'elapsed_sec': time.perf_counter()-begin})
        raise
    finally: torch.save(model.state_dict(), out/'finished.pt')
    print(result, flush=True)


if __name__ == '__main__': main()
