"""Bounded, label-invariant retention of verified mixture-search modes.

These states are initialization candidates only. Every subsequent K-class fit
is optimized and certified under its own original-data objective.
"""
from __future__ import annotations

import hashlib
import json
from copy import deepcopy

import numpy as np
from scipy.optimize import linear_sum_assignment
import torch


PROBABILITY_TOLERANCE = 1e-3  # Start diversity only, not a convergence threshold.
POSTERIOR_MEMORY_LIMIT = 64*1024**2


def state_digest(state):
    digest = hashlib.sha256()
    for name, value in sorted(state.items()):
        array = value.detach().cpu().contiguous().numpy()
        digest.update(json.dumps([name, str(array.dtype), list(array.shape)]).encode())
        digest.update(array.tobytes())
    return digest.hexdigest()


def data_signature(tensors):
    """Hash active model inputs in blocks; irrelevant dataframe columns are absent."""
    digest = hashlib.sha256()
    for name in ('X', 'Z', 'Y', 'subject_idx'):
        value = tensors[name].detach()
        digest.update(json.dumps([name, str(value.dtype), list(value.shape)]).encode())
        for first in range(0, len(value), 8192):
            block = value[first:first+8192].cpu().contiguous().numpy()
            digest.update(block.tobytes())
    subjects = np.asarray(tensors['subjects'])
    digest.update(json.dumps([str(subjects.dtype), subjects.tolist()],
                            ensure_ascii=False, default=str).encode())
    return digest.hexdigest()


def posterior_distance(first, second):
    """Maximum probability change after optimal permutation of class labels."""
    first, second = np.asarray(first), np.asarray(second)
    if first.shape != second.shape or first.ndim != 2 or not first.size:
        return np.inf
    cost = ((first*first).mean(axis=0)[:, None]
            + (second*second).mean(axis=0)[None, :]
            - 2*(first.T@second)/len(first))
    rows, columns = linear_sum_assignment(cost)
    return float(np.abs(first[:, rows]-second[:, columns]).max())


def diverse_finalists(bank, limit):
    """Reserve a refinement for a distinct initialization branch, within limit."""
    ordered = bank.finalists(len(bank.candidates))
    ordered = [candidate for candidate in ordered
               if not candidate.metadata.get('inherited_anchor', False)]
    if limit <= 1 or not ordered:
        return ordered[:limit]
    selected = [ordered[0]]
    origin = ordered[0].metadata.get('search_branch', 'primary')
    other = next((candidate for candidate in ordered[1:]
                  if candidate.metadata.get('search_branch', 'primary') != origin), None)
    if other is not None:
        selected.append(other)
    selected.extend(candidate for candidate in ordered
                    if all(candidate is not item for item in selected))
    return selected[:limit]


def export_alternative(bank, chosen, factory, tensors, config, primary_probabilities):
    """Retain one positive-information certified, posterior-distinct endpoint."""
    diagnostics = {'enabled': True, 'retained_count': 0,
        'posterior_diversity_tolerance': PROBABILITY_TOLERANCE,
        'posterior_memory_limit_bytes': POSTERIOR_MEMORY_LIMIT, 'skip_reason': ''}
    memory = 4*int(tensors['N'])*int(config['K'])*8
    diagnostics['estimated_posterior_bytes'] = memory
    if memory > POSTERIOR_MEMORY_LIMIT:
        diagnostics['skip_reason'] = 'mode_retention_resource_budget'
        return [], diagnostics
    eligible = []
    policy_candidates, _ = bank._eligible()
    for candidate in policy_candidates:
        precision = candidate.metadata.get('precision') or {}
        information = precision.get('diagnostics', precision)
        if (candidate is not chosen and candidate.converged
                and candidate.metadata.get('precision_certified', False)
                and information.get('precision_positive_information', False)):
            eligible.append(candidate)
    # Prefer a surviving endpoint from the other source branch. This preserves
    # search ancestry rather than discarding it solely for a lower current-K LL.
    origin = chosen.metadata.get('search_branch', 'primary')
    eligible.sort(key=lambda candidate:
        (candidate.metadata.get('search_branch', 'primary') != origin, candidate.loglik),
        reverse=True)
    call = tuple(tensors[key] for key in ('X', 'Z', 'Y', 'subject_idx', 'N'))
    for candidate in eligible:
        model = factory(int(config['K']))
        model.load_state_dict(candidate.state)
        if model.numerical_guard_reasons():
            continue
        probabilities = model.posterior_probs(*call).detach().cpu().numpy()
        distance = posterior_distance(primary_probabilities, probabilities)
        if not np.isfinite(distance) or distance <= PROBABILITY_TOLERANCE:
            continue
        state = {name: value.detach().cpu().clone()
                 for name, value in candidate.state.items()}
        payload = {'format_version': 1, 'config': deepcopy(config),
            'data_signature': data_signature(tensors), 'state': state,
            'state_sha256': state_digest(state), 'loglik': candidate.loglik,
            'source_rep': candidate.source_rep, 'posterior_distance': distance,
            'source_branch': candidate.metadata.get('search_branch', 'primary'),
            'precision_certified': True}
        diagnostics.update(retained_count=1, alternative_loglik=candidate.loglik,
                           posterior_distance=distance)
        return [payload], diagnostics
    diagnostics['skip_reason'] = 'no_distinct_certified_alternative'
    return [], diagnostics


def load_alternative(previous, model, tensors, config):
    """Check provenance and shapes before using an optional internal warm start."""
    diagnostics = {'loaded': False, 'skip_reason': 'no_retained_alternative'}
    payloads = getattr(previous, '_search_modes', ())
    if not payloads:
        return None, diagnostics
    if not isinstance(payloads, (list, tuple)):
        diagnostics['skip_reason'] = 'invalid_retained_mode_container'
        return None, diagnostics
    signature = None
    for payload in payloads[:1]:  # One extra branch is the supported bounded policy.
        try:
            expected = dict(config, K=int(previous.ng))
            if (payload.get('format_version') != 1 or payload.get('config') != expected
                    or not payload.get('precision_certified', False)):
                diagnostics['skip_reason'] = 'mode_configuration_mismatch'
                continue
            signature = data_signature(tensors) if signature is None else signature
            if payload['data_signature'] != signature:
                diagnostics['skip_reason'] = 'mode_data_mismatch'
                continue
            state = payload['state']
            if state_digest(state) != payload['state_sha256']:
                diagnostics['skip_reason'] = 'mode_state_integrity_mismatch'
                continue
            current = model.state_dict()
            if state.keys() != current.keys():
                diagnostics['skip_reason'] = 'mode_state_shape_mismatch'
                continue
            for name, value in state.items():
                expected_shape = current[name].shape
                if name == 'beta': expected_shape = (int(previous.ng), model.p)
                if name == 'pi_logits': expected_shape = (int(previous.ng),)
                if tuple(value.shape) != tuple(expected_shape) or not bool(torch.isfinite(value).all()):
                    raise ValueError('mode_state_shape_or_value_mismatch')
            diagnostics.update(loaded=True, skip_reason='', source_rep=payload['source_rep'],
                loglik=payload['loglik'], state_sha256=payload['state_sha256'])
            return payload, diagnostics
        except (KeyError, ValueError, TypeError, AttributeError) as error:
            diagnostics['skip_reason'] = str(error)
    return None, diagnostics


def init_alternative(model, payload, split_rank=0):
    """Copy shared raw parameters and split one prior without changing density."""
    state = payload['state']
    source = int(payload['config']['K'])
    if not 1 < source < model.K:
        raise ValueError('A retained mode must have fewer classes than the target')
    logits = state['pi_logits'].clone()
    logits[-1] = 0.
    probabilities = torch.softmax(logits, dim=0)
    rank = int(split_rank) % source
    parent = int(torch.argsort(probabilities, descending=True, stable=True)[rank])
    expanded = {name: value.detach().clone() for name, value in model.state_dict().items()}
    for name, value in state.items():
        if name not in {'beta', 'pi_logits'}:
            expanded[name] = value.to(device=expanded[name].device, dtype=expanded[name].dtype).clone()
    beta = state['beta'].clone()
    beta[0, 0] = 0.
    expanded['beta'][:source] = beta.to(expanded['beta'])
    expanded['beta'][source:] = beta[parent].to(expanded['beta'])
    weights = torch.zeros(model.K, dtype=probabilities.dtype, device=probabilities.device)
    weights[:source] = probabilities
    mass = probabilities[parent]/(model.K-source+1)
    weights[parent] = mass
    weights[source:] = mass
    weights = weights.clamp_min(1e-12)
    expanded['pi_logits'] = torch.log(weights/weights[-1]).to(expanded['pi_logits'])
    model.load_state_dict(expanded)
    model._component_split_diagnostics = {
        'split_source_classes': source, 'split_parent_component': parent,
        'split_parent_prior_rank': rank, 'split_added_components': model.K-source,
        'split_parent_policy': 'descending_prior_cycle',
        'split_prior_floor_active': bool((model._class_probs() <= 1e-10).any()),
        'retained_source_loglik': payload['loglik'],
        'retained_source_state_sha256': payload['state_sha256'],
    }
