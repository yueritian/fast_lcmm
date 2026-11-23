"""Read-only full-row score, information and posterior audit; never refit."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time
from independent_information import information_certificate

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--case', required=True)
    parser.add_argument('--manifest', required=True)
    parser.add_argument('--source-root', required=True)
    parser.add_argument('--compare-case')
    parser.add_argument('--require-same-start', action='store_true',
        help='Require identical B bytes, seed and fit controls for controlled comparisons')
    args = parser.parse_args()
    source_root = Path(args.source_root).resolve()
    sys.path.insert(0, str(source_root / 'src'))
    import numpy as np
    import pandas as pd
    import torch
    from fast_lcmm import adjusted_rand_index
    from fast_lcmm._state import restore_model
    from fast_lcmm._multlcmm import _prepare_multivariate
    from run_logged_job import atomic_json
    torch.set_num_threads(1)
    started = time.perf_counter()
    case = Path(args.case)
    context = json.loads((case/'CONTEXT.json').read_text(encoding='utf-8-sig'))
    loaded = Path(sys.modules['fast_lcmm._multlcmm'].__file__).resolve()
    if loaded != source_root/'src/fast_lcmm/_multlcmm.py':
        raise ValueError('Audit loaded a different engine source root')
    engine_hashes = {p.relative_to(source_root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted((source_root/'src/fast_lcmm').glob('*.py'))}
    if engine_hashes != context['engine_sha256']:
        raise ValueError('Audit engine differs from the frozen fitting engine')
    manifest = json.loads(Path(args.manifest).read_text(encoding='utf-8-sig'))
    stored_manifest = json.loads((case/'PREPROCESSING_MANIFEST.json').read_text(encoding='utf-8-sig'))
    comparison_keys = ('input_sha256','formula','markers','scale','time_divisor',
                       'links','intnodes','node_type','epsY')
    if any(manifest.get(key) != stored_manifest.get(key) for key in comparison_keys):
        raise ValueError('Audit preprocessing differs from the fit')
    raw = Path(manifest['input'])
    if hashlib.sha256(raw.read_bytes()).hexdigest() != manifest['input_sha256']:
        raise ValueError('Frozen input hash changed')
    markers = manifest['markers']
    columns = ['ID', 'Time', *markers]
    frame = (pd.read_parquet(raw, columns=columns) if raw.suffix.lower() == '.parquet'
             else pd.read_csv(raw, usecols=columns)).dropna().sort_values(['ID', 'Time'])
    frame['Time01'] = frame['Time'] / manifest['time_divisor']
    for marker in markers:
        scale = manifest['scale'][marker]
        frame[marker] = (frame[marker] - scale['mean']) / scale['sd']
    path = case / 'fitted_result.pt'
    result = torch.load(path, map_location='cpu', weights_only=False)
    model = restore_model(result, 'cpu', torch.float64)
    if model.q != 1 or any(name not in ('linear', 'beta', 'splines') for name in model.link_names):
        raise ValueError('This audit supports continuous random-intercept models only')
    if model.link_names != manifest.get('links', ['linear'] * len(markers)):
        raise ValueError('Saved model links differ from frozen specification')
    tensors = _prepare_multivariate(frame, manifest['formula'], 'ID', '~ 1',
        torch.device('cpu'), tensor_dtype=torch.float64, standardize_y=False)
    call = tuple(tensors[key] for key in ('X', 'Z', 'Y', 'subject_idx', 'N'))
    bases = {name: param.detach().clone() for name, param in model.named_parameters()}
    specs, pieces, size = [], [], 0
    for name, param in model.named_parameters():
        mask = torch.full(param.shape, param.requires_grad, dtype=torch.bool)
        if name == 'beta': mask[0, 0] = False
        if name == 'pi_logits': mask[-1] = False
        if name == 'chol_D': mask[:] = False
        indices = mask.reshape(-1).nonzero().reshape(-1)
        if not indices.numel(): continue
        specs.append((name, indices, size, indices.numel()))
        pieces.append(param.detach().reshape(-1)[indices])
        size += indices.numel()
    if size != result.npm or size > 64:
        raise ValueError('Identified parameter count mismatch or audit resource limit')
    flat = torch.cat(pieces).requires_grad_(True)
    def objective(values):
        parameters = dict(bases)
        for name, indices, offset, count in specs:
            parameters[name] = bases[name].reshape(-1).scatter(
                0, indices, values[offset:offset+count]).reshape(bases[name].shape)
        return torch.func.functional_call(model, parameters, call)
    value = objective(flat)
    gradient = torch.autograd.grad(value, flat)[0]
    # Deliberately use the entire original row likelihood, with no optimizer
    # correction, subject chunking, ridge term, or engine precision helper.
    information = torch.autograd.functional.hessian(objective, flat)
    certificate = information_certificate(information, normalize=any(name != 'linear' for name in model.link_names))
    cutoff = certificate['threshold']
    with torch.no_grad(): probabilities = model.posterior_probs(*call).numpy()
    stored = result.pprob.sort_values('subject_id').reset_index(drop=True)
    on_disk = pd.read_csv(case / 'postprob.csv').sort_values('subject_id').reset_index(drop=True)
    probability_columns = [f'prob_class{k+1}' for k in range(result.ng)]
    ids = np.asarray(tensors['subjects'])
    if not np.array_equal(stored.subject_id.to_numpy(), ids):
        raise ValueError('Saved subject IDs do not match input')
    posterior_error = float(np.max(np.abs(probabilities - stored[probability_columns].to_numpy())))
    disk_error = float(np.max(np.abs(probabilities - on_disk[probability_columns].to_numpy())))
    classes_match = bool(np.array_equal(probabilities.argmax(1) + 1, stored['class'].to_numpy()))
    disk_classes_match = bool(np.array_equal(probabilities.argmax(1)+1, on_disk['class'].to_numpy()))
    ll = -float(value.detach())
    bic = -2 * ll + size * np.log(tensors['N'])
    maximum_score = float(gradient.detach().abs().max())
    guards = model.numerical_guard_reasons()
    passed = bool(result.conv == 1 and maximum_score <= 1e-4 and
        bool(torch.isfinite(information).all()) and certificate['positive'] and
        not guards and abs(ll-result.loglik) <= 1e-8 and abs(bic-result.BIC) <= 1e-8 and
        posterior_error <= 1e-10 and disk_error <= 1e-10 and classes_match and disk_classes_match and
        np.array_equal(on_disk.subject_id.to_numpy(), ids))
    audit = {'audit_pass': passed, 'K': result.ng, 'N': tensors['N'], 'L': len(frame),
        'M': len(markers), 'conv': result.conv, 'loglik': ll, 'BIC': float(bic),
        'max_abs_original_total_score': maximum_score, 'min_information_eigenvalue': certificate['min_eigenvalue'],
        'information_threshold': cutoff, 'free_parameters': size, 'guards': guards,
        'information_certificate': certificate,
        'posterior_max_error': posterior_error, 'disk_posterior_max_error': disk_error,
        'classes_match': classes_match, 'disk_classes_match': disk_classes_match,
        'full_original_row_objective': True,
        'optimizer_or_precision_called': False, 'R_execution': False,
        'result_sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
        'input_sha256': manifest['input_sha256'], 'audit_engine_sha256': engine_hashes,
        'audit_loaded_optimizer_path': str(loaded), 'elapsed_sec': time.perf_counter()-started}
    if args.compare_case:
        other_context = json.loads((Path(args.compare_case)/'CONTEXT.json').read_text(encoding='utf-8-sig'))
        other_manifest = json.loads((Path(args.compare_case)/'PREPROCESSING_MANIFEST.json').read_text(encoding='utf-8-sig'))
        if any(manifest.get(key) != other_manifest.get(key) for key in comparison_keys):
            raise ValueError('Comparison input or preprocessing differs')
        same_start = (context.get('B') is not None and other_context.get('B') is not None
            and context['B']['sha256'] == other_context['B']['sha256']
            and context['B']['ng'] == other_context['B']['ng'])
        controls = ('seed','ng','device','rep','maxiter','minit_maxiter')
        same_controls = (all(context['controls'][key] == other_context['controls'][key] for key in controls)
            and context['effective_rep'] == other_context['effective_rep']
            and context['effective_maxiter'] == other_context['effective_maxiter']
            and context['dtype'] == other_context['dtype']
            and context['torch_threads'] == other_context['torch_threads'])
        if args.require_same_start and not (same_start and same_controls):
            raise ValueError('Controlled comparison requires identical B, seed and fit controls')
        other = torch.load(Path(args.compare_case)/'fitted_result.pt', map_location='cpu', weights_only=False)
        reference = other.pprob[['subject_id', 'class']].rename(columns={'class': 'reference_class'})
        joined = stored[['subject_id', 'class']].merge(reference, on='subject_id', validate='one_to_one')
        if other.ng != result.ng or len(joined) != tensors['N']:
            raise ValueError('Comparison has a different K or subject set')
        audit['comparison'] = {'reference_case': str(Path(args.compare_case).resolve()),
            'delta_BIC': result.BIC-other.BIC, 'delta_loglik': result.loglik-other.loglik,
            'ARI': adjusted_rand_index(joined.reference_class.to_numpy(), joined['class'].to_numpy()),
            'same_initialization_result': same_start, 'same_fit_controls': same_controls,
            'reference_search_branches': other_context['controls'].get('search_branches', 1),
            'current_search_branches': context['controls'].get('search_branches', 1),
            'controlled_same_start_required': args.require_same_start}
    atomic_json(case/'VERIFIED.json', audit)
    print(json.dumps({key: value for key,value in audit.items() if key != 'audit_engine_sha256'}), flush=True)
    if not passed: raise ValueError('Saved result failed independent original-objective audit')


if __name__ == '__main__':
    main()
