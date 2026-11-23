"""Fit exactly one continuous search case from frozen preprocessing metadata.

No reference endpoints or labels enter fitting. Mixture cases require an
explicit saved initialization result. Use run_logged_job.py and
audit_optimizer_run.py outside this driver for resource limits and checkpoints.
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
import sys
import time
import traceback
import warnings

ROOT = Path(__file__).resolve().parents[2]
PREPROCESSING_KEYS = ('input_sha256', 'formula', 'markers', 'scale', 'time_divisor')


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024**2), b''):
            digest.update(block)
    return digest.hexdigest()


def clean(value):
    if isinstance(value, dict):
        return {str(key): clean(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if hasattr(value, 'tolist'):
        return clean(value.tolist())
    return value


def atomic_json(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    with temporary.open('w', encoding='utf-8') as stream:
        json.dump(clean(value), stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def atomic_torch(value, path, torch):
    temporary = path.with_suffix(path.suffix + '.tmp')
    with temporary.open('wb') as stream:
        torch.save(value, stream)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def atomic_csv(frame, path):
    temporary = path.with_suffix(path.suffix + '.tmp')
    with temporary.open('w', encoding='utf-8', newline='') as stream:
        frame.to_csv(stream, index=False)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def event(out, name, **details):
    row = clean({'event': name, 'timestamp': dt.datetime.now().astimezone().isoformat(),
                 **details})
    with (out / 'driver_events.jsonl').open('a', encoding='utf-8') as stream:
        stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
        stream.flush()
        os.fsync(stream.fileno())
    print(json.dumps(row, ensure_ascii=False, allow_nan=False), flush=True)


def select_source(source_root):
    selected = Path(source_root).resolve() if source_root else ROOT
    source = selected / 'src'
    package = source / 'fast_lcmm'
    if not (package / '__init__.py').is_file():
        raise ValueError(f'Source root must contain src/fast_lcmm: {selected}')
    # An audit wrapper may already have imported and instrumented the engine.
    # Replacing that module would lose its checkpoints, so reject a mismatch.
    for name, module in list(sys.modules.items()):
        if name == 'fast_lcmm' or name.startswith('fast_lcmm.'):
            filename = getattr(module, '__file__', None)
            if filename and not Path(filename).resolve().is_relative_to(package):
                raise ValueError('Preloaded fast_lcmm differs from --source-root; '
                                 'select the same source in the audit wrapper before import')
    sys.path.insert(0, str(source))
    engine = importlib.import_module('fast_lcmm')
    if Path(engine.__file__).resolve().parent != package:
        raise ValueError('Imported engine does not match the selected source root')
    return selected, engine


def engine_hashes(source_root):
    return {path.relative_to(source_root).as_posix(): sha256(path)
            for path in sorted((source_root / 'src' / 'fast_lcmm').glob('*.py'))}


def load_start(path, manifest, frame, ng, torch, np):
    path = path.resolve()
    payload = path.read_bytes()
    digest = hashlib.sha256(payload).hexdigest()
    result = torch.load(io.BytesIO(payload), weights_only=False, map_location='cpu')
    if not 1 <= int(getattr(result, 'ng', 0)) < ng:
        raise ValueError('Saved initialization must have fewer classes than the requested fit')
    if getattr(result, '_model_kind', '') != 'multlcmm':
        raise ValueError('Saved initialization must be a complete multlcmm result')
    checks = {
        'fixed_formula': manifest['formula'], 'random_formula': '~ 1',
        'outcomes': manifest['markers'], 'n_subjects': int(frame.ID.nunique()),
        'n_obs': len(frame),
    }
    for name, expected in checks.items():
        actual = getattr(result, name, None)
        if name == 'outcomes' and actual is not None:
            actual = list(actual)
        if actual != expected:
            raise ValueError(f'Saved initialization differs on {name}')
    if not np.array_equal(np.asarray(result.subject_ids), frame.ID.unique()):
        raise ValueError('Saved initialization has different subject IDs or ordering')
    config = getattr(result, '_model_config', {})
    if (config.get('M') != len(manifest['markers']) or config.get('q') != 1
            or config.get('link_names') != manifest.get('links', ['linear'] * len(manifest['markers']))):
        raise ValueError('Saved initialization has different markers, links or random effects')
    provenance = getattr(result, '_search_portfolio_provenance', None)
    metadata_path = None
    if provenance is None:
        for name in ('PREPROCESSING_MANIFEST.json', 'manifest.json'):
            candidate = path.parent / name
            if candidate.is_file():
                metadata_path = candidate
                provenance = json.loads(candidate.read_text(encoding='utf-8-sig'))
                break
    if not isinstance(provenance, dict):
        raise ValueError('Saved initialization lacks verifiable preprocessing metadata')
    for key in PREPROCESSING_KEYS:
        if provenance.get(key) != manifest[key]:
            raise ValueError(f'Saved initialization preprocessing differs on {key}')
    for key in ('links', 'intnodes', 'node_type', 'epsY'):
        if key in manifest and provenance.get(key) != manifest[key]:
            raise ValueError(f'Saved initialization link specification differs on {key}')
    return result, {'path': str(path), 'sha256': digest, 'ng': int(result.ng),
                    'conv': int(result.conv), 'loglik': float(result.loglik),
                    'metadata_path': str(metadata_path) if metadata_path else None,
                    'metadata_sha256': sha256(metadata_path) if metadata_path else None,
                    'preprocessing_verified': True}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--ng', type=int, required=True)
    parser.add_argument('--rep', type=int, default=5)
    parser.add_argument('--maxiter', type=int, default=10)
    parser.add_argument('--minit-maxiter', type=int, default=80)
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    parser.add_argument('--source-root', help='Root containing the chosen src/fast_lcmm')
    parser.add_argument('--search-branches', type=int, choices=[1, 2], default=1)
    parser.add_argument('--start-result', help='Matching saved initialization .pt; required for ng>1')
    args = parser.parse_args()
    if min(args.ng, args.rep, args.maxiter, args.minit_maxiter) < 1:
        parser.error('ng, rep and iteration budgets must be positive')
    if args.ng == 1 and args.start_result:
        parser.error('ng=1 fits a fresh model and does not accept --start-result')
    if args.ng > 1 and not args.start_result:
        parser.error('ng>1 requires --start-result; no implicit K=1 fit is performed')
    return args


def main():
    args = parse_args()
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    row = {'status': 'starting', 'K': args.ng, 'seed': args.seed, 'R_used': False,
           'truth_used': False, 'includes_implicit_fits': False}
    event(out, 'case_begin', controls=vars(args))
    try:
        source_root, engine = select_source(args.source_root)
        import numpy as np
        import pandas as pd
        import torch
        from fast_lcmm._fit import _score_diagnostics
        from fast_lcmm._multlcmm import _prepare_multivariate
        from fast_lcmm._state import restore_model

        torch.set_num_threads(1)
        manifest_path = Path(args.manifest).resolve()
        manifest_payload = manifest_path.read_bytes()
        manifest = json.loads(manifest_payload.decode('utf-8-sig'))
        for key in ('input', *PREPROCESSING_KEYS):
            if key not in manifest:
                raise ValueError(f'Frozen manifest lacks {key}')
        path = Path(manifest['input']).resolve()
        if sha256(path) != manifest['input_sha256']:
            raise ValueError('Input does not match the frozen manifest')
        markers = manifest['markers']
        if (not isinstance(markers, list) or not markers
                or len(markers) != len(set(markers))):
            raise ValueError('Manifest markers must be a nonempty unique list')
        divisor = float(manifest['time_divisor'])
        if not math.isfinite(divisor) or divisor <= 0:
            raise ValueError('Invalid frozen time divisor')
        columns = ['ID', 'Time', *markers]
        frame = (pd.read_parquet(path, columns=columns) if path.suffix.lower() == '.parquet'
                 else pd.read_csv(path, usecols=columns)).dropna().sort_values(['ID', 'Time'])
        links = manifest.get('links', ['linear'] * len(markers))
        if len(links) != len(markers) or any(name not in ('linear', 'beta', 'splines') for name in links):
            raise ValueError('Only continuous linear, beta and splines links are supported')
        frame['Time01'] = frame['Time'] / divisor
        for name in markers:
            scale = manifest['scale'][name]
            mean, sd = float(scale['mean']), float(scale['sd'])
            if not math.isfinite(mean) or not math.isfinite(sd) or sd <= 0:
                raise ValueError(f'Invalid frozen scale for {name}')
            frame[name] = (frame[name] - mean) / sd
        if not len(frame) or not np.isfinite(frame[['Time', 'Time01', *markers]].to_numpy()).all():
            raise ValueError('Preprocessed fitting input is empty or nonfinite')
        if sha256(path) != manifest['input_sha256']:
            raise ValueError('Input changed while preprocessing')
        source_hashes = engine_hashes(source_root)
        effective_rep = 1 if args.ng == 1 else args.rep
        effective_maxiter = args.minit_maxiter if args.ng == 1 else args.maxiter
        context = {'manifest_path': str(manifest_path), 'manifest': manifest,
            'manifest_sha256': hashlib.sha256(manifest_payload).hexdigest(),
            'input_path': str(path), 'input_sha256': manifest['input_sha256'],
            'formula': manifest['formula'], 'markers': markers, 'scale': manifest['scale'],
            'time_divisor': divisor, 'N': int(frame.ID.nunique()), 'L': len(frame), 'M': len(markers),
            'controls': vars(args), 'effective_rep': effective_rep,
            'effective_maxiter': effective_maxiter, 'dtype': 'float64', 'torch_threads': 1,
            'torch_interop_threads': torch.get_num_interop_threads(), 'R_used': False,
            'truth_used': False, 'source_root': str(source_root),
            'engine_file': str(Path(engine.__file__).resolve()), 'engine_sha256': source_hashes,
            'driver_sha256': sha256(Path(__file__)), 'python': sys.version,
            'torch': torch.__version__, 'cuda': torch.version.cuda, 'B': None}
        atomic_json(out / 'PREPROCESSING_MANIFEST.json', manifest)
        atomic_json(out / 'CONTEXT.json', context)
        start = None
        if args.start_result:
            start, context['B'] = load_start(Path(args.start_result), manifest, frame, args.ng, torch, np)
            atomic_json(out / 'CONTEXT.json', context)
        event(out, 'input_verified', N=context['N'], L=context['L'], M=context['M'], B=context['B'])
        if args.device == 'cuda':
            if not torch.cuda.is_available():
                raise ValueError('CUDA was requested but is unavailable')
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        fit_begin = time.perf_counter()
        event(out, 'fit_begin', K=args.ng, effective_rep=effective_rep,
              effective_maxiter=effective_maxiter)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            fit = engine.multlcmm(data=frame, fixed=manifest['formula'], subject='ID',
                random='~ 1', link=links, ng=args.ng, B=start,
                rep=effective_rep, maxiter=effective_maxiter, seed=args.seed,
                device=args.device, dtype='float64', verbose=False,
                **{key: manifest[key] for key in ('intnodes', 'node_type', 'epsY') if key in manifest},
                **({'search_branches': args.search_branches} if args.search_branches != 1 else {}))
        if args.device == 'cuda':
            torch.cuda.synchronize()
        fit_elapsed = time.perf_counter() - fit_begin
        gpu_peak = torch.cuda.max_memory_allocated() if args.device == 'cuda' else 0
        fit._search_portfolio_provenance = {key: manifest[key] for key in PREPROCESSING_KEYS}
        fit._search_portfolio_provenance.update({key: manifest[key]
            for key in ('links', 'intnodes', 'node_type', 'epsY') if key in manifest})
        # Persist returned states and every diagnostic before independent checks.
        atomic_torch(fit, out / 'fitted_result.pt', torch)
        atomic_csv(fit.pprob, out / 'postprob.csv')
        atomic_json(out / 'CANDIDATE_DIAGNOSTICS.json', fit.rep_diagnostics)
        row.update({'status': 'fit_saved_unverified', 'N': context['N'], 'L': context['L'],
            'M': context['M'], 'B_K': int(start.ng) if start is not None else None,
            'loglik': fit.loglik, 'BIC': fit.BIC, 'AIC': fit.AIC, 'conv': fit.conv,
            'niter': fit.niter, 'elapsed_sec': fit_elapsed, 'fit_elapsed_sec': fit_elapsed,
            'gpu_peak_allocated_bytes': gpu_peak, 'diagnostics': fit.fit_diagnostics,
            'candidate_diagnostics': fit.rep_diagnostics,
            'selected_source_rep': fit.fit_diagnostics.get('selected_source_rep'),
            'warnings': [str(item.message) for item in caught],
            'warning_categories': [item.category.__name__ for item in caught],
            'effective_rep': effective_rep, 'effective_maxiter': effective_maxiter})
        atomic_json(out / 'RESULT.json', row)
        event(out, 'fit_saved', loglik=fit.loglik, BIC=fit.BIC, conv=fit.conv,
              elapsed_sec=fit_elapsed, selected_source_rep=row['selected_source_rep'])
        verify_begin = time.perf_counter()
        tensors = _prepare_multivariate(frame, manifest['formula'], 'ID', '~ 1',
            torch.device(args.device), tensor_dtype=torch.float64, standardize_y=False)
        call = tuple(tensors[key] for key in ('X', 'Z', 'Y', 'subject_idx', 'N'))
        persisted = torch.load(out / 'fitted_result.pt', weights_only=False, map_location='cpu')
        score = _score_diagnostics(restore_model(persisted, args.device), call)
        row['score'] = score
        row['loglik_reproduction_error'] = abs(score['evaluated_loglik'] - fit.loglik)
        row['verification_elapsed_sec'] = time.perf_counter() - verify_begin
        atomic_json(out / 'RESULT.json', row)
        if row['loglik_reproduction_error'] > 1e-8:
            raise ValueError('Saved model did not reproduce the reported likelihood')
        if fit.conv == 1 and not score['score_satisfied']:
            raise ValueError('Reported convergence failed the independent full-score check')
        if engine_hashes(source_root) != source_hashes:
            raise ValueError('Engine source files changed during this validation task')
        row.update({'status': 'completed', 'saved_model_score_verified': True,
                    'raw_information_independently_verified': False,
                    'total_driver_elapsed_sec': time.perf_counter() - started,
                    'result_sha256': sha256(out / 'fitted_result.pt'),
                    'postprob_sha256': sha256(out / 'postprob.csv')})
        atomic_json(out / 'RESULT.json', row)
        event(out, 'case_completed', K=args.ng, conv=fit.conv,
              loglik=fit.loglik, BIC=fit.BIC, score=score,
              total_driver_elapsed_sec=row['total_driver_elapsed_sec'])
    except Exception as exc:
        row.update({'status': 'failed', 'error': str(exc), 'error_type': type(exc).__name__,
                    'total_driver_elapsed_sec': time.perf_counter() - started})
        atomic_json(out / 'RESULT.json', row)
        with (out / 'driver_failure.log').open('a', encoding='utf-8') as stream:
            traceback.print_exc(file=stream)
            stream.flush()
            os.fsync(stream.fileno())
        event(out, 'case_failed', error=str(exc), error_type=type(exc).__name__)
        raise


if __name__ == '__main__':
    main()
