"""Replay one owned linear precision checkpoint without a new multistart fit.

The original audit context/event binds the initial state to its full input.
An independent CPU audit evaluates the original full-row score and Hessian;
it never calls optimizer or subject-chunk information helpers.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import importlib
import io
import json
import math
import os
from pathlib import Path
import re
import sys
import time
import traceback
import warnings

STATE_LIMIT = 128 * 1024**2
FREE_LIMIT = 64
FULL_HESSIAN_WORK_LIMIT = 1_000_000_000


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha256(path):
    checksum = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024**2), b''):
            checksum.update(block)
    return checksum.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def safe(value):
    if isinstance(value, dict):
        return {str(key): safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [safe(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if hasattr(value, 'tolist'):
        return safe(value.tolist())
    return value


def atomic_json(path, payload):
    temporary = path.with_suffix(path.suffix + '.tmp')
    with temporary.open('w', encoding='utf-8') as stream:
        json.dump(safe(payload), stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def atomic_torch(path, payload, torch):
    temporary = path.with_suffix(path.suffix + '.tmp')
    with temporary.open('wb') as stream:
        torch.save(payload, stream)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def event(out, stage, **details):
    payload = safe({'stage': stage, 'timestamp': dt.datetime.now().astimezone().isoformat(),
                    **details})
    with (out / 'events.jsonl').open('a', encoding='utf-8') as stream:
        stream.write(json.dumps(payload, ensure_ascii=False, allow_nan=False) + '\n')
        stream.flush()
        os.fsync(stream.fileno())
    atomic_json(out / 'STATUS.json', payload)
    print(json.dumps(payload, ensure_ascii=False, allow_nan=False), flush=True)


def engine_hashes(root):
    return {path.relative_to(root).as_posix(): sha256(path)
            for path in sorted((root / 'src' / 'fast_lcmm').glob('*.py'))}


def select_source(root):
    package = root / 'src' / 'fast_lcmm'
    require((package / '__init__.py').is_file(), 'Source root must contain src/fast_lcmm')
    for name, module in list(sys.modules.items()):
        if name == 'fast_lcmm' or name.startswith('fast_lcmm.'):
            filename = getattr(module, '__file__', None)
            require(not filename or Path(filename).resolve().is_relative_to(package),
                    'Preloaded engine differs from the selected source root')
    sys.path.insert(0, str(root / 'src'))
    module = importlib.import_module('fast_lcmm._multlcmm')
    require(Path(module.__file__).resolve() == package / '_multlcmm.py',
            'Imported model engine differs from the selected source root')
    precision = importlib.import_module('fast_lcmm._stationarity')
    require(Path(precision.__file__).resolve() == package / '_stationarity.py',
            'Imported precision engine differs from the selected source root')
    return module, precision


def argument_value(arguments, name):
    positions = [index for index, value in enumerate(arguments) if value == name]
    require(len(positions) == 1 and positions[0] + 1 < len(arguments),
            f'Original context must contain exactly one {name}')
    return arguments[positions[0] + 1]


def verify_owned_metadata(case, checkpoint):
    manifest_path = case / 'manifest.json'
    template_path = case / 'fitted_result.pt'
    context_path = checkpoint.parent / 'SOURCE_CONTEXT.json'
    events_path = checkpoint.parent / 'events.jsonl'
    for path in (manifest_path, template_path, checkpoint, context_path, events_path):
        require(path.is_file(), f'Missing owned input: {path}')
    require(checkpoint.stat().st_size <= STATE_LIMIT and template_path.stat().st_size <= STATE_LIMIT,
            'Owned model payload exceeds the validation load limit')
    match = re.fullmatch(r'(\d{4,})_linear_precision_initial\.pt', checkpoint.name)
    require(match is not None, 'Expected an audit-owned *_linear_precision_initial.pt checkpoint')
    ordinal = int(match[1])
    manifest, context = read_json(manifest_path), read_json(context_path)
    require(manifest.get('R_execution') is False and context.get('R_execution') is False,
            'Original case and audit must explicitly record no R execution')
    arguments = context['arguments']
    require(Path(argument_value(arguments, '--out')).resolve() == case,
            'Checkpoint audit belongs to another case directory')
    require(int(argument_value(arguments, '--k')) == int(manifest['K']),
            'Original requested K differs from the case manifest')
    input_path = Path(manifest['input'])
    if not input_path.is_absolute():
        input_path = case / input_path
    input_path = input_path.resolve()
    require(Path(argument_value(arguments, '--input')).resolve() == input_path,
            'Checkpoint context and case name different complete inputs')
    require(context['input_sha256_by_argument'].get('--input') == manifest['input_sha256'],
            'Checkpoint context and case input digests differ')
    require(sha256(input_path) == manifest['input_sha256'], 'Complete input digest changed')
    original_hashes = {key.replace('\\', '/'): value
                       for key, value in context['engine_sha256'].items()}
    manifest_hashes = {key.replace('\\', '/'): value
                       for key, value in manifest['engine_sha256'].items()}
    require(original_hashes == manifest_hashes, 'Original audit/case engine digests differ')
    require(context['script_sha256'] == manifest['source_file_sha256'],
            'Original audit/case driver digests differ')
    begins, finishes = [], []
    for line in events_path.read_text(encoding='utf-8-sig').splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        if record.get('ordinal') == ordinal:
            if record.get('event') == 'optimizer_begin':
                begins.append(record)
            elif record.get('event') in ('optimizer_finished', 'optimizer_resumed'):
                finishes.append(record)
    require(len(begins) == 1, 'Checkpoint must bind to exactly one optimizer_begin event')
    begin = begins[0]
    require(begin['stage'] == 'linear_precision' and int(begin['K']) in (1, int(manifest['K'])),
            'Original event is not a supported case precision stage')
    require(begin['checkpoint_sha256'] == sha256(checkpoint),
            'Initial checkpoint digest differs from its original event')
    require(isinstance(begin['controls'], list) and len(begin['controls']) == 1
            and math.isfinite(float(begin['controls'][0])) and float(begin['controls'][0]) > 0
            and begin.get('kwargs', {}) == {}, 'Unsupported original precision controls')
    require(len(finishes) <= 1, 'Ambiguous original precision terminal event')
    if finishes:
        require(finishes[0]['stage'] == begin['stage'] and finishes[0]['K'] == begin['K'],
                'Original begin/terminal event stage differs')
    bound = {'case': str(case), 'checkpoint': str(checkpoint),
        'checkpoint_sha256': sha256(checkpoint), 'manifest_path': str(manifest_path),
        'manifest_sha256': sha256(manifest_path), 'template_path': str(template_path),
        'template_sha256': sha256(template_path), 'original_context_path': str(context_path),
        'original_context_sha256': sha256(context_path), 'original_events_path': str(events_path),
        'original_events_sha256': sha256(events_path), 'input_path': str(input_path),
        'input_sha256': manifest['input_sha256'], 'recorded_begin': begin,
        'recorded_terminal': finishes[0] if finishes else None,
        'original_engine_sha256': original_hashes, 'original_torch': context['torch']}
    return manifest, bound


def full_score(model, call, torch):
    parameters = [value for value in model.parameters() if value.requires_grad]
    loss = model(*call)
    gradients = torch.autograd.grad(loss, parameters, allow_unused=True)
    active = [gradient.detach() for gradient in gradients if gradient is not None and gradient.numel()]
    maximum = max((float(gradient.abs().max()) for gradient in active), default=math.inf)
    finite = bool(torch.isfinite(loss)) and bool(active) and math.isfinite(maximum)
    finite = finite and all(bool(torch.isfinite(gradient).all()) for gradient in active)
    guards = [f'{name}:{reason}' for name, child in model.named_modules()
              if hasattr(child, 'numerical_guard_reasons')
              for reason in child.numerical_guard_reasons()]
    return {'evaluated_loglik': -float(loss.detach()), 'max_abs_score': maximum,
            'score_tol': 1e-4, 'raw_score_satisfied': bool(finite and maximum <= 1e-4),
            'numerical_guard_active': bool(guards), 'numerical_guard_reasons': guards,
            'score_satisfied': bool(finite and maximum <= 1e-4 and not guards)}


def fixed_coordinates(model, torch):
    values = {}
    for name, parameter in model.named_parameters():
        mask = torch.full(parameter.shape, not parameter.requires_grad,
                          dtype=torch.bool, device=parameter.device)
        if name == 'beta':
            mask[0, 0] = True
        elif name == 'pi_logits':
            mask[-1] = True
        elif name == 'chol_D':
            mask[:] = True
        indices = mask.reshape(-1).nonzero().reshape(-1)
        if indices.numel():
            values[name] = {'indices': indices.detach().cpu().tolist(),
                            'values': parameter.detach().reshape(-1)[indices].cpu().clone()}
    return values


def independent_information(model, call, out, torch):
    bases = {name: parameter.detach().clone() for name, parameter in model.named_parameters()}
    pieces, specifications, names, size = [], [], [], 0
    for name, parameter in model.named_parameters():
        mask = torch.full(parameter.shape, parameter.requires_grad, dtype=torch.bool)
        if name == 'beta':
            mask[0, 0] = False
        elif name == 'pi_logits':
            mask[-1] = False
        elif name == 'chol_D':
            mask[:] = False
        indices = mask.reshape(-1).nonzero().reshape(-1)
        if not indices.numel():
            continue
        count = int(indices.numel())
        pieces.append(parameter.detach().reshape(-1)[indices])
        specifications.append((name, indices, size, count))
        names.extend(f'{name}[{int(index)}]' for index in indices)
        size += count
    require(0 < size <= FREE_LIMIT, 'Independent full-information coordinate limit exceeded')
    work = int(call[2].numel()) * size * size
    require(work <= FULL_HESSIAN_WORK_LIMIT, 'Independent full-information work limit exceeded')
    flat = torch.cat(pieces).requires_grad_(True)
    evaluations = 0
    def objective(values):
        nonlocal evaluations
        evaluations += 1
        parameters = dict(bases)
        for name, indices, start, count in specifications:
            parameters[name] = bases[name].reshape(-1).scatter(
                0, indices, values[start:start + count]).reshape(bases[name].shape)
        return torch.func.functional_call(model, parameters, call)
    started = time.perf_counter()
    score = full_score(model, call, torch)
    value = objective(flat)
    gradient = torch.autograd.grad(value, flat)[0]
    require(bool(torch.isfinite(value)) and bool(torch.isfinite(gradient).all()),
            'Independent original score is nonfinite')
    report = {'audit_completed': False, 'information_method': 'original_full_row_functional_hessian',
        'device': 'cpu', 'dtype': 'float64', 'torch_threads': 1, 'score': score,
        'free_parameters': size, 'curvature_work_estimate': work,
        'curvature_work_limit': FULL_HESSIAN_WORK_LIMIT, 'parameter_names': names,
        'original_gradient': gradient.detach().tolist(),
        'identified_max_abs_score': float(gradient.detach().abs().max())}
    atomic_json(out / 'CPU_FULL_AUDIT.json', report)
    event(out, 'cpu_full_hessian_started', work_estimate=work, free_parameters=size)
    hessian = torch.autograd.functional.hessian(objective, flat)
    require(bool(torch.isfinite(hessian).all()), 'Independent original Hessian is nonfinite')
    symmetric = (hessian + hessian.T) / 2
    eigenvalues = torch.linalg.eigvalsh(symmetric)
    cutoff = max(1e-10, float(eigenvalues[-1]) * 1e-12)
    positive = bool(eigenvalues[0] > cutoff)
    report.update({'audit_completed': True, 'raw_hessian': hessian.detach().tolist(),
        'symmetric_hessian': symmetric.detach().tolist(), 'raw_eigenvalues': eigenvalues.tolist(),
        'hessian_asymmetry': float((hessian - hessian.T).abs().max()),
        'information_cutoff': cutoff, 'positive_information': positive,
        'precision_certified': bool(score['score_satisfied'] and positive),
        'full_row_hessian_calls': 1, 'objective_evaluations': evaluations,
        'elapsed_sec': time.perf_counter() - started})
    atomic_json(out / 'CPU_FULL_AUDIT.json', report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case', required=True)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--source-root', required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cuda')
    args = parser.parse_args()
    case, checkpoint = Path(args.case).resolve(), Path(args.checkpoint).resolve()
    source_root, out = Path(args.source_root).resolve(), Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=False)
    total_begin = time.perf_counter()
    summary = {'status': 'validating', 'fresh_fit': False, 'R_execution': False,
               'truth_used': False, 'new_multistart_search': False}
    event(out, 'validating_owned_stage', case=str(case), checkpoint=str(checkpoint))
    try:
        manifest, bound = verify_owned_metadata(case, checkpoint)
        hashes = engine_hashes(source_root)
        require(hashes, 'Selected frozen engine source is missing')
        context = {**bound, 'manifest': manifest, 'source_root': str(source_root),
            'engine_sha256': hashes, 'driver_sha256': sha256(Path(__file__)),
            'device': args.device, 'torch_threads': 1, 'dtype': 'float64',
            'fresh_fit': False, 'R_execution': False, 'truth_used': False,
            'scope': 'One owned precision stage continuation; no new API fit or model search'}
        atomic_json(out / 'CONTEXT.json', context)
        model_module, precision_module = select_source(source_root)
        import numpy as np
        import pandas as pd
        import torch
        torch.set_num_threads(1)
        require(str(torch.__version__) == bound['original_torch'],
                'Replay Torch version differs from the original checkpoint runtime')
        require(args.device != 'cuda' or torch.cuda.is_available(), 'CUDA requested but unavailable')
        payload = torch.load(io.BytesIO(checkpoint.read_bytes()), weights_only=True, map_location='cpu')
        template = torch.load(io.BytesIO(Path(bound['template_path']).read_bytes()),
                              weights_only=False, map_location='cpu')
        config = dict(template._model_config)
        K = int(payload['K'])
        require(K == int(bound['recorded_begin']['K']), 'Checkpoint K differs from its original event')
        require(int(template.ng) == int(manifest['K']) and template.fixed_formula == manifest['formula']
                and list(template.outcomes) == manifest['markers'] and template.random_formula == '~ 1',
                'Original fitted template differs from case model metadata')
        markers = manifest['markers']
        require(len(markers) >= 2 and config['q'] == 1
                and config['link_names'] == ['linear'] * len(markers)
                and all(item.get('trainable') is True for item in config['link_kwargs']),
                'Replay supports trainable all-linear multivariate random-intercept models')
        for name in ('p', 'q', 'M'):
            require(int(payload[name]) == int(config[name]), f'Checkpoint/template dimension differs: {name}')
        require(payload['link_names'] == config['link_names'], 'Checkpoint/template links differ')
        config['K'] = K
        model = model_module.CommonLatentProcessLCMM(**config).to(args.device, torch.float64)
        model.load_state_dict(payload['state_dict'], strict=True)
        parameters = dict(model.named_parameters())
        require(parameters.keys() == payload['requires_grad'].keys(),
                'Checkpoint requires_grad metadata does not cover the selected model parameters')
        for name, parameter in parameters.items():
            require(isinstance(payload['requires_grad'][name], bool), 'Invalid checkpoint requires_grad value')
            parameter.requires_grad_(payload['requires_grad'][name])
        require(all(bool(torch.isfinite(value).all()) for value in model.state_dict().values()),
                'Checkpoint model contains nonfinite values')
        require(all(not value.is_floating_point() or value.dtype == torch.float64
                    for value in payload['state_dict'].values()), 'Checkpoint is not float64')
        time_scale = float(template._time_scale)
        require(math.isfinite(time_scale) and time_scale > 0, 'Invalid original model time scale')
        subject, raw_time = manifest.get('subject', 'ID'), manifest.get('raw_time_col', 'Time')
        model_time = manifest.get('model_time_col', 'Time01')
        columns = [subject, raw_time, *markers]
        input_path = Path(bound['input_path'])
        frame = (pd.read_parquet(input_path, columns=columns) if input_path.suffix.lower() == '.parquet'
                 else pd.read_csv(input_path, usecols=columns))
        frame = frame.dropna(subset=columns).sort_values([subject, raw_time]).reset_index(drop=True)
        require(len(frame) == int(manifest['rows']) and frame[subject].nunique() == int(manifest['subjects']),
                'Original complete cohort dimensions do not reproduce')
        divisor = float(manifest['time_divisor'])
        require(math.isfinite(divisor) and divisor > 0, 'Invalid original time divisor')
        frame[model_time] = frame[raw_time] / divisor
        for marker in markers:
            scale = manifest['scale'][marker]
            require(math.isfinite(float(scale['mean'])) and math.isfinite(float(scale['sd']))
                    and float(scale['sd']) > 0, 'Invalid frozen marker scaling')
            require(math.isclose(float(frame[marker].mean()), float(scale['mean']), rel_tol=1e-12, abs_tol=1e-12)
                    and math.isclose(float(frame[marker].std(ddof=1)), float(scale['sd']), rel_tol=1e-12, abs_tol=1e-12),
                    f'Original full-input scaling does not reproduce: {marker}')
            frame[marker] = (frame[marker] - scale['mean']) / scale['sd']
        require(np.isfinite(frame[[raw_time, model_time, *markers]].to_numpy()).all(),
                'Preprocessed input contains nonfinite values')
        tensors = model_module._prepare_multivariate(frame, manifest['formula'], subject, '~ 1',
            torch.device(args.device), tensor_dtype=torch.float64, standardize_y=False, time_scale=time_scale)
        require(tensors['n_fixed'] == model.p and tensors['n_random'] == model.q
                and tensors['outcomes'] == markers and tensors['M'] == model.M,
                'Prepared complete input differs from checkpoint model design')
        require(np.array_equal(tensors['subjects'], np.asarray(template.subject_ids)),
                'Original subject identity/order does not reproduce')
        fixed_before = fixed_coordinates(model, torch)
        def state_payload():
            return {'state_dict': {name: value.detach().cpu().clone() for name, value in model.state_dict().items()},
                'requires_grad': {name: value.requires_grad for name, value in model.named_parameters()},
                'K': K, 'p': model.p, 'q': model.q, 'M': model.M, 'model_config': config,
                'link_names': model.link_names, 'markers': markers, 'formula': manifest['formula'],
                'scale': manifest['scale'], 'time_divisor': divisor, 'time_scale': time_scale,
                'input_sha256': bound['input_sha256'], 'source_case': str(case),
                'checkpoint_path': str(checkpoint), 'checkpoint_sha256': bound['checkpoint_sha256'],
                'source_ordinal': bound['recorded_begin']['ordinal'], 'source_stage': 'linear_precision',
                'original_events_path': bound['original_events_path'],
                'original_events_sha256': bound['original_events_sha256'], 'engine_sha256': hashes,
                'fresh_fit': False, 'R_execution': False}
        atomic_torch(out / 'initial_state.pt', state_payload(), torch)
        require(all(torch.equal(value.detach().cpu(), payload['state_dict'][name])
                    for name, value in model.state_dict().items()), 'Restored initial state changed checkpoint bytes')
        context.update({'K': K, 'original_case_K': int(manifest['K']), 'p': model.p, 'q': model.q, 'M': model.M,
            'N': tensors['N'], 'L': len(frame), 'saved_time_scale': time_scale, 'model_config': config,
            'requires_grad': payload['requires_grad'], 'fixed_coordinates': fixed_before,
            'initial_state_sha256': sha256(out / 'initial_state.pt'),
            'loaded_model_module': str(Path(model_module.__file__).resolve()),
            'loaded_precision_module': str(Path(precision_module.__file__).resolve())})
        atomic_json(out / 'CONTEXT.json', context)
        call = tuple(tensors[key] for key in ('X', 'Z', 'Y', 'subject_idx', 'N'))
        before = full_score(model, call, torch)
        summary.update({'K': K, 'N': tensors['N'], 'L': len(frame), 'M': model.M,
                        'before_score': before, 'initial_state_saved': True})
        atomic_json(out / 'SUMMARY.json', summary)
        if 'cpu_rng' in payload:
            torch.set_rng_state(payload['cpu_rng'])
        if args.device == 'cuda':
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        require(engine_hashes(source_root) == hashes
                and sha256(input_path) == bound['input_sha256']
                and sha256(checkpoint) == bound['checkpoint_sha256']
                and sha256(case / 'manifest.json') == bound['manifest_sha256']
                and sha256(Path(bound['template_path'])) == bound['template_sha256']
                and sha256(Path(bound['original_context_path'])) == bound['original_context_sha256']
                and sha256(Path(bound['original_events_path'])) == bound['original_events_sha256'],
                'Frozen provenance changed before precision replay')
        event(out, 'precision_started', K=K, before_score=before)
        precision_started = time.perf_counter()
        precision_error = None
        returned = None
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            try:
                returned = precision_module.polish_linear_stationarity(model, tensors,
                    float(bound['recorded_begin']['controls'][0]))
            except Exception:
                precision_error = traceback.format_exc()
        if args.device == 'cuda':
            torch.cuda.synchronize()
        precision_elapsed = time.perf_counter() - precision_started
        gpu_peak = torch.cuda.max_memory_allocated() if args.device == 'cuda' else 0
        atomic_torch(out / 'final_state.pt', state_payload(), torch)
        summary.update({'status': 'precision_saved', 'precision_return': returned,
            'precision_error': precision_error, 'precision_elapsed_sec': precision_elapsed,
            'gpu_peak_allocated_bytes': gpu_peak, 'warnings': [str(item.message) for item in caught],
            'final_state_sha256': sha256(out / 'final_state.pt'),
            'original_precision_elapsed_sec': (bound['recorded_terminal'] or {}).get('elapsed_sec')})
        atomic_json(out / 'SUMMARY.json', summary)
        event(out, 'precision_saved', elapsed_sec=precision_elapsed, gpu_peak_allocated_bytes=gpu_peak,
              precision_error=precision_error)
        require(precision_error is None, 'Precision stage raised; retained final state and traceback are saved')
        after = full_score(model, call, torch)
        fixed_after = fixed_coordinates(model, torch)
        fixed_unchanged = fixed_before.keys() == fixed_after.keys() and all(
            fixed_before[name]['indices'] == fixed_after[name]['indices']
            and torch.equal(fixed_before[name]['values'], fixed_after[name]['values']) for name in fixed_before)
        grad_flags_unchanged = payload['requires_grad'] == {
            name: value.requires_grad for name, value in model.named_parameters()}
        roundoff = max(1e-10, 64 * torch.finfo(torch.float64).eps * abs(before['evaluated_loglik']))
        ll_non_degraded = after['evaluated_loglik'] >= before['evaluated_loglik'] - roundoff
        summary.update({'after_score': after, 'fixed_coordinates_unchanged': fixed_unchanged,
            'requires_grad_unchanged': grad_flags_unchanged, 'likelihood_roundoff_allowance': roundoff,
            'likelihood_not_degraded': ll_non_degraded,
            'loglik_change': after['evaluated_loglik'] - before['evaluated_loglik']})
        atomic_json(out / 'SUMMARY.json', summary)
        require(fixed_unchanged and grad_flags_unchanged, 'Identified/fixed coordinates or gradient flags changed')
        require(ll_non_degraded, 'Original likelihood decreased beyond roundoff')
        audit_begin = time.perf_counter()
        cpu_model = model_module.CommonLatentProcessLCMM(**config).to('cpu', torch.float64)
        cpu_model.load_state_dict({name: value.detach().cpu() for name, value in model.state_dict().items()}, strict=True)
        for name, parameter in cpu_model.named_parameters():
            parameter.requires_grad_(payload['requires_grad'][name])
        cpu_call = tuple(value.detach().cpu() if isinstance(value, torch.Tensor) else value for value in call)
        event(out, 'cpu_full_audit_started', K=K)
        audit = independent_information(cpu_model, cpu_call, out, torch)
        cpu_agreement = abs(audit['score']['evaluated_loglik'] - after['evaluated_loglik']) <= roundoff
        unchanged = engine_hashes(source_root) == hashes and sha256(Path(__file__)) == context['driver_sha256']
        for path_key, hash_key in (('checkpoint', 'checkpoint_sha256'), ('manifest_path', 'manifest_sha256'),
                ('template_path', 'template_sha256'), ('original_context_path', 'original_context_sha256'),
                ('original_events_path', 'original_events_sha256'), ('input_path', 'input_sha256')):
            unchanged = unchanged and sha256(Path(bound[path_key])) == bound[hash_key]
        claimed = bool(isinstance(returned, dict) and returned.get('converged', False))
        summary.update({'status': 'completed', 'cpu_full_audit': audit,
            'cpu_full_audit_elapsed_sec': time.perf_counter() - audit_begin,
            'cpu_loglik_agreement': cpu_agreement, 'source_and_inputs_unchanged': unchanged,
            'precision_reported_converged': claimed, 'independent_precision_certified': audit['precision_certified'],
            'total_elapsed_sec': time.perf_counter() - total_begin,
            'interpretation': 'One precision-stage continuation; not a new API fit or matched end-to-end benchmark'})
        atomic_json(out / 'SUMMARY.json', summary)
        require(unchanged and cpu_agreement, 'Frozen provenance changed or CPU original likelihood disagrees')
        require(not claimed or audit['precision_certified'], 'Claimed precision convergence failed original CPU score/information')
        require(audit['precision_certified'], 'Replayed point did not pass the independent raw score/information certificate')
        event(out, 'completed', precision_elapsed_sec=precision_elapsed,
              cpu_full_audit_elapsed_sec=summary['cpu_full_audit_elapsed_sec'],
              independent_precision_certified=True, total_elapsed_sec=summary['total_elapsed_sec'])
    except Exception as error:
        summary.update({'status': 'failed', 'error': str(error), 'error_type': type(error).__name__,
                        'total_elapsed_sec': time.perf_counter() - total_begin,
                        'initial_state_saved': (out / 'initial_state.pt').exists(),
                        'final_state_saved': (out / 'final_state.pt').exists()})
        atomic_json(out / 'SUMMARY.json', summary)
        with (out / 'failure.log').open('a', encoding='utf-8') as stream:
            traceback.print_exc(file=stream)
            stream.flush()
            os.fsync(stream.fileno())
        event(out, 'failed', error=str(error), initial_state_saved=summary['initial_state_saved'],
              final_state_saved=summary['final_state_saved'])
        raise


if __name__ == '__main__':
    main()
