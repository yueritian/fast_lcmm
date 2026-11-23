"""Independently audit each saved alternate mode on all original input rows."""
from __future__ import annotations

import argparse
from copy import copy
import hashlib
import json
from pathlib import Path
import sys

from run_logged_job import atomic_json
from independent_information import information_certificate


def digest_state(state):
    value = hashlib.sha256()
    for name, tensor in sorted(state.items()):
        array = tensor.detach().cpu().contiguous().numpy()
        value.update(json.dumps([name, str(array.dtype), list(array.shape)]).encode())
        value.update(array.tobytes())
    return value.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case', required=True)
    parser.add_argument('--manifest', required=True)
    parser.add_argument('--source-root', required=True)
    args = parser.parse_args()
    case, root = Path(args.case).resolve(), Path(args.source_root).resolve()
    sys.path.insert(0, str(root/'src'))
    import numpy as np
    import pandas as pd
    import torch
    from fast_lcmm._multlcmm import _prepare_multivariate
    from fast_lcmm._state import restore_model
    torch.set_num_threads(1)
    context = json.loads((case/'CONTEXT.json').read_text(encoding='utf-8-sig'))
    hashes = {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
              for p in sorted((root/'src/fast_lcmm').glob('*.py'))}
    if hashes != context['engine_sha256']:
        raise ValueError('Retained-mode audit engine differs from fit')
    primary = json.loads((case/'VERIFIED.json').read_text(encoding='utf-8-sig'))
    if not primary['audit_pass']:
        raise ValueError('Primary original-row audit must pass first')
    result_path = case/'fitted_result.pt'
    if hashlib.sha256(result_path.read_bytes()).hexdigest() != primary['result_sha256']:
        raise ValueError('Saved result changed after primary verification')
    result = torch.load(result_path, weights_only=False, map_location='cpu')
    payloads = getattr(result, '_search_modes', ())
    if len(payloads) > 1:
        raise ValueError('Supported policy retains at most one alternate mode')
    audits = []
    if payloads:
        manifest = json.loads(Path(args.manifest).read_text(encoding='utf-8-sig'))
        raw = Path(manifest['input'])
        if hashlib.sha256(raw.read_bytes()).hexdigest() != manifest['input_sha256']:
            raise ValueError('Input changed before mode verification')
        markers = manifest['markers']
        columns = ['ID', 'Time', *markers]
        frame = (pd.read_parquet(raw, columns=columns) if raw.suffix.lower() == '.parquet'
                 else pd.read_csv(raw, usecols=columns)).dropna().sort_values(['ID', 'Time'])
        frame['Time01'] = frame.Time/manifest['time_divisor']
        for marker in markers:
            scale = manifest['scale'][marker]
            frame[marker] = (frame[marker]-scale['mean'])/scale['sd']
        tensors = _prepare_multivariate(frame, manifest['formula'], 'ID', '~ 1',
            torch.device('cpu'), tensor_dtype=torch.float64, standardize_y=False)
        call = tuple(tensors[key] for key in ('X', 'Z', 'Y', 'subject_idx', 'N'))
        signature = hashlib.sha256()
        for key in ('X', 'Z', 'Y', 'subject_idx'):
            tensor = tensors[key]
            signature.update(json.dumps([key, str(tensor.dtype), list(tensor.shape)]).encode())
            signature.update(tensor.detach().contiguous().numpy().tobytes())
        subjects = np.asarray(tensors['subjects'])
        signature.update(json.dumps([str(subjects.dtype), subjects.tolist()],
                                   ensure_ascii=False, default=str).encode())
        for payload in payloads:
            if (digest_state(payload['state']) != payload['state_sha256']
                    or signature.hexdigest() != payload['data_signature']):
                raise ValueError('Retained-mode state or data provenance differs')
            alternate = copy(result)
            alternate._model_state = payload['state']
            model = restore_model(alternate, 'cpu', torch.float64)
            if model.q != 1 or any(name not in ('linear', 'beta', 'splines') for name in model.link_names):
                raise ValueError('This independent mode audit supports continuous random-intercept models')
            if payload['config'] != result._model_config:
                raise ValueError('Retained-mode configuration differs from the saved fitted model')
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
                raise ValueError('Retained-mode independent parameter count mismatch')
            flat = torch.cat(pieces).requires_grad_(True)
            def objective(values):
                parameters = dict(bases)
                for name, indices, offset, count in specs:
                    parameters[name] = bases[name].reshape(-1).scatter(
                        0, indices, values[offset:offset+count]).reshape(bases[name].shape)
                return torch.func.functional_call(model, parameters, call)
            value = objective(flat)
            gradient = torch.autograd.grad(value, flat)[0]
            information = torch.autograd.functional.hessian(objective, flat)
            certificate = information_certificate(information, normalize=any(name != 'linear' for name in model.link_names))
            cutoff = certificate['threshold']
            probabilities = model.posterior_probs(*call).detach().numpy()
            guards = model.numerical_guard_reasons()
            valid = bool(torch.isfinite(value) and torch.isfinite(gradient).all()
                and torch.isfinite(information).all() and gradient.abs().max() <= 1e-4
                and certificate['positive'] and abs(-float(value.detach())-payload['loglik']) <= 1e-8
                and np.isfinite(probabilities).all() and (probabilities >= 0).all()
                and np.allclose(probabilities.sum(axis=1), 1., atol=1e-10, rtol=0) and not guards)
            audits.append({'audit_pass': valid, 'loglik': -float(value.detach()),
                'max_abs_original_total_score': float(gradient.abs().max()),
                'min_information_eigenvalue': certificate['min_eigenvalue'], 'information_threshold': cutoff,
                'information_certificate': certificate,
                'free_parameters': size, 'source_branch': payload['source_branch'],
                'state_sha256': payload['state_sha256'], 'guards': guards})
    report = {'audit_pass': all(row['audit_pass'] for row in audits), 'retained_count': len(audits),
        'modes': audits, 'full_original_row_objective': True,
        'optimizer_or_precision_called': False, 'R_execution': False}
    atomic_json(case/'MODES_VERIFIED.json', report)
    print(json.dumps(report), flush=True)
    if not report['audit_pass']:
        raise ValueError('A retained initialization mode failed independent certification')


if __name__ == '__main__':
    main()
