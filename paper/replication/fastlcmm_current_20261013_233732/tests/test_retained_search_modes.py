"""Retained search states must preserve density, provenance and total budgets."""
from copy import deepcopy
import importlib
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

from fast_lcmm._modes import (data_signature, diverse_finalists, init_alternative,
                             load_alternative, posterior_distance, state_digest)
from fast_lcmm._selection import CandidateBank, posterior_diagnostics

module = importlib.import_module('fast_lcmm._multlcmm')


def inputs():
    frame = pd.DataFrame({'ID': np.repeat(np.arange(6), 4),
        'Time': np.tile(np.linspace(0., 1., 4), 6)})
    frame['Y1'] = np.repeat(np.linspace(-2., 2., 6), 4)+frame.Time
    frame['Y2'] = .7*frame.Y1-.2*frame.Time
    tensors = module._prepare_multivariate(frame, 'Y1 + Y2 ~ Time', 'ID', '~ 1',
        torch.device('cpu'), tensor_dtype=torch.float64, standardize_y=False)
    return frame, tensors


def models():
    _, tensors = inputs()
    config = dict(K=2, p=2, q=1, M=2, link_names=['linear']*2,
                  link_kwargs=[{'trainable': True}]*2, gh_nodes=20)
    source = module.CommonLatentProcessLCMM(**config).double()
    with torch.no_grad():
        source.beta.copy_(torch.tensor([[0., .3], [1.4, -.2]]))
        source.pi_logits.copy_(torch.tensor([-.8, 0.]))
        source.log_sigma.copy_(torch.tensor([-.3, .2]))
        source.link_fns[0].intercept.fill_(.4)
        source.link_fns[1].log_scale.fill_(.2)
    state = deepcopy(source.state_dict())
    payload = dict(format_version=1, config=config, state=state,
        state_sha256=state_digest(state), data_signature=data_signature(tensors),
        precision_certified=True, source_rep=3, loglik=module._current_ll(source, tensors))
    target = module.CommonLatentProcessLCMM(**dict(config, K=4)).double()
    return source, target, tensors, payload


def test_probability_diversity_is_invariant_to_class_numbering():
    first = np.array([[.8, .1, .1], [.1, .7, .2], [.2, .3, .5]])
    assert posterior_distance(first, first[:, [2, 0, 1]]) < 1e-15
    second = np.array([[.4, .3, .3], [.3, .4, .3], [.3, .3, .4]])
    assert posterior_distance(first, second) == pytest.approx(
        posterior_distance(first[:, [1, 2, 0]], second[:, [2, 1, 0]]))
    assert posterior_distance(first, second) > .1


@pytest.mark.parametrize('rank', [0, 1, 2, 3])
def test_expanding_a_retained_mode_preserves_original_density(rank):
    source, target, tensors, payload = models()
    init_alternative(target, payload, rank)
    assert module._current_ll(target, tensors) == pytest.approx(
        module._current_ll(source, tensors), abs=1e-10)
    assert 'identical_mixture_components' in target.numerical_guard_reasons()
    assert target._component_split_diagnostics['split_parent_prior_rank'] == rank % source.K


@pytest.mark.parametrize('names', [('linear', 'beta'), ('linear', 'splines'), ('beta', 'splines')])
def test_retained_expansion_preserves_nonlinear_links_and_combined_posteriors(names):
    _, tensors = inputs()
    kwargs = [{'trainable': True} if name == 'linear' else {} for name in names]
    config = dict(K=2, p=2, q=1, M=2, link_names=list(names), link_kwargs=kwargs, gh_nodes=20)
    source = module.CommonLatentProcessLCMM(**config).double()
    target = module.CommonLatentProcessLCMM(**dict(config, K=4)).double()
    for model in (source, target):
        model.fit_links(tensors['Y'].numpy())
    with torch.no_grad():
        source.beta.copy_(torch.tensor([[0., .3], [1.4, -.2]]))
        source.pi_logits.copy_(torch.tensor([-.8, 0.]))
    state = deepcopy(source.state_dict())
    payload = dict(config=config, state=state, loglik=module._current_ll(source, tensors),
                   state_sha256=state_digest(state))
    call = tuple(tensors[key] for key in ('X', 'Z', 'Y', 'subject_idx', 'N'))
    before = source.posterior_probs(*call)
    init_alternative(target, payload, split_rank=0)
    assert module._current_ll(target, tensors) == pytest.approx(payload['loglik'], abs=1e-10)
    after = target.posterior_probs(*call)
    parent = target._component_split_diagnostics['split_parent_component']
    combined = after[:, :2].clone()
    combined[:, parent] += after[:, 2:].sum(dim=1)
    torch.testing.assert_close(combined, before, atol=1e-12, rtol=1e-12)


@pytest.mark.parametrize('failure', ['data', 'state', 'config', 'container'])
def test_invalid_mode_is_skipped_without_changing_target(failure):
    _, target, tensors, payload = models()
    previous = SimpleNamespace(ng=2, _search_modes=[payload])
    if failure == 'data': tensors = dict(tensors, Y=tensors['Y']+.1)
    elif failure == 'state': payload['state']['log_sigma'][0] += .1
    elif failure == 'config': payload['config'] = dict(payload['config'], q=2)
    else: previous._search_modes = {'bad': 'container'}
    before = deepcopy(target.state_dict())
    loaded, diagnostic = load_alternative(previous, target, tensors, dict(payload['config'], K=4, q=1))
    assert loaded is None and diagnostic['skip_reason']
    for name, value in target.state_dict().items():
        torch.testing.assert_close(value, before[name], atol=0, rtol=0)


def test_valid_mode_roundtrip_and_irrelevant_labels_do_not_enter_signature(tmp_path):
    _, target, tensors, payload = models()
    path = tmp_path/'mode.pt'
    torch.save(payload, path)
    saved = torch.load(path, weights_only=False)
    previous = SimpleNamespace(ng=2, _search_modes=[saved])
    loaded, diagnostic = load_alternative(previous, target, tensors, dict(payload['config'], K=4))
    assert loaded is not None and diagnostic['loaded']
    frame, _ = inputs()
    frame['generated_class'] = np.arange(len(frame)) % 4
    changed = module._prepare_multivariate(frame, 'Y1 + Y2 ~ Time', 'ID', '~ 1',
        torch.device('cpu'), tensor_dtype=torch.float64, standardize_y=False)
    assert data_signature(changed) == data_signature(tensors)


def test_candidate_retention_and_finalists_preserve_another_branch_within_limit():
    bank = CandidateBank(keep=2, grouping_metadata='search_branch')
    support = posterior_diagnostics(np.full((4, 2), .5), 2, .01)
    for rep, (ll, branch) in enumerate([(-90., 'primary'), (-91., 'primary'),
                                      (-100., 'retained'), (-92., 'primary')], 1):
        bank.add(ll, {}, False, 1, rep, support, {'search_branch': branch})
    finalists = diverse_finalists(bank, 2)
    assert len(finalists) == 2 and finalists[0].loglik == -90.
    assert finalists[1].metadata['search_branch'] == 'retained'
    assert diverse_finalists(bank, 1)[0].loglik == -90.
    assert len(bank.candidates) == 3


def previous_fit():
    return SimpleNamespace(ng=2, conv=1, loglik=1e9,
        latent_fixef=np.array([[0., .2], [1.4, -.1]]), proportions=np.array([.4, .6]),
        outcome_intercepts=None, stderr=np.ones(2), ranef_var=np.ones((1, 1)),
        link_params=[{'link': 'linear', 'intercept': 0., 'scale': 1.}]*2)


@pytest.mark.parametrize('rep,explicit', [(4, False), (1, False), (4, True)])
def test_optional_mode_search_preserves_optimizer_and_refinement_limits(monkeypatch, rep, explicit):
    frame, _ = inputs()
    calls, refinements = [], []
    def fit(model, tensors, *args, **kwargs):
        calls.append(deepcopy(model._component_split_diagnostics))
        return module._current_ll(model, tensors), False, 1, {}
    def polish(model, tensors, *args):
        refinements.append(True)
        return module._current_ll(model, tensors), False, 0, ''
    monkeypatch.setattr(module, '_fit_one', fit)
    monkeypatch.setattr(module, '_lbfgs_loop', polish)
    monkeypatch.setattr('fast_lcmm._stationarity.polish_stationarity', lambda *args: None)
    result = module.multlcmm(frame, 'Y1 + Y2 ~ Time', 'ID', ng=3, B=previous_fit(),
        rep=rep, maxiter=1, n_finalists=2, device='cpu', dtype='float64', verbose=False,
        search_branches=2, start_strategies='residual_quantile' if explicit else None)
    assert len(calls) == rep and len(refinements) <= 2
    diagnostic = result.optimization_notes['mode_search']
    assert diagnostic['optimized_start_count'] == rep
    if rep > 1 and not explicit:
        assert diagnostic['cached_anchor']['optimizer_calls'] == 0
        assert not diagnostic['cached_anchor']['verified_converged']
        assert all(row['source_rep'] != 0 for row in result.rep_diagnostics
                   if row['start_strategy'] == 'polish_finalist')
    else:
        assert not diagnostic['allocation_enabled']


def test_failed_splits_leave_an_uncertified_cached_fallback(monkeypatch):
    frame, _ = inputs()
    original = module._init_from_prev
    def initialize(model, previous, tensors, **kwargs):
        if kwargs.get('split_rank', 0) > 0:
            raise FloatingPointError('injected initialization failure')
        return original(model, previous, tensors, **kwargs)
    def forbidden(*args, **kwargs):
        raise AssertionError('The duplicate anchor must not be optimized or refined')
    monkeypatch.setattr(module, '_init_from_prev', initialize)
    monkeypatch.setattr(module, '_fit_one', forbidden)
    monkeypatch.setattr(module, '_lbfgs_loop', forbidden)
    result = module.multlcmm(frame, 'Y1 + Y2 ~ Time', 'ID', ng=3, B=previous_fit(),
        rep=3, maxiter=1, device='cpu', dtype='float64', verbose=False, search_branches=2)
    assert result.conv == 2 and result.fit_diagnostics['selected_source_rep'] == 0
    assert result.optimization_notes['mode_search']['optimized_start_count'] == 0
    assert 'not_converged' in result.fit_warnings


def test_optional_branch_preserves_every_original_separated_start(monkeypatch):
    frame, _ = inputs()
    starts = []
    def record(model, tensors, *args, **kwargs):
        starts.append(deepcopy(model.state_dict()))
        return module._current_ll(model, tensors), False, 1, {}
    monkeypatch.setattr(module, '_fit_one', record)
    monkeypatch.setattr(module, '_lbfgs_loop', lambda m, t, *a:
                        (module._current_ll(m, t), False, 0, ''))
    monkeypatch.setattr('fast_lcmm._stationarity.polish_stationarity', lambda *args: None)
    controls = dict(data=frame, fixed='Y1 + Y2 ~ Time', subject='ID', ng=3,
        B=previous_fit(), rep=5, maxiter=1, device='cpu', dtype='float64', verbose=False)
    module.multlcmm(**controls, search_branches=1)
    original = starts[:]
    starts.clear()
    module.multlcmm(**controls, search_branches=2)
    assert len(original) == len(starts) == 5
    for old, current in zip(original[1:], starts[:-1]):
        for name, value in old.items():
            torch.testing.assert_close(value, current[name], atol=0, rtol=0)


@pytest.mark.parametrize('rep', [2, 5, 20])
def test_two_available_branches_share_the_requested_total_budget(monkeypatch, rep):
    frame, tensors = inputs()
    source, _, _, payload = models()
    previous = previous_fit()
    previous._search_modes = [payload]
    starts = []
    def record(model, tensors, *args, **kwargs):
        starts.append(deepcopy(model._component_split_diagnostics))
        return module._current_ll(model, tensors), False, 1, {}
    monkeypatch.setattr(module, '_fit_one', record)
    monkeypatch.setattr(module, '_lbfgs_loop', lambda m, t, *a:
                        (module._current_ll(m, t), False, 0, ''))
    monkeypatch.setattr('fast_lcmm._stationarity.polish_stationarity', lambda *args: None)
    result = module.multlcmm(frame, 'Y1 + Y2 ~ Time', 'ID', ng=3, B=previous,
        rep=rep, maxiter=1, device='cpu', dtype='float64', verbose=False, search_branches=2)
    diagnostic = result.optimization_notes['mode_search']
    assert diagnostic['alternative']['loaded']
    assert len(starts) == diagnostic['optimized_start_count'] == rep
    assert diagnostic['primary_optimizer_budget'] == rep-rep//2
    assert diagnostic['alternate_optimizer_budget'] == rep//2
    alternate = [row for row in starts if 'retained_source_state_sha256' in row]
    assert len(alternate) == rep//2
    assert [row['split_parent_prior_rank'] for row in alternate] == [i % source.K for i in range(rep//2)]
    assert diagnostic['refined_finalists'] <= 3


def test_failed_retained_initialization_keeps_its_actual_origin(monkeypatch):
    frame, _ = inputs()
    _, _, _, payload = models()
    previous = previous_fit()
    previous._search_modes = [payload]
    def failure(*args, **kwargs):
        raise FloatingPointError('injected retained state failure')
    monkeypatch.setattr('fast_lcmm._modes.init_alternative', failure)
    monkeypatch.setattr(module, '_fit_one', lambda m, t, *a, **kw:
                        (module._current_ll(m, t), False, 1, {}))
    monkeypatch.setattr(module, '_lbfgs_loop', lambda m, t, *a:
                        (module._current_ll(m, t), False, 0, ''))
    monkeypatch.setattr('fast_lcmm._stationarity.polish_stationarity', lambda *args: None)
    result = module.multlcmm(frame, 'Y1 + Y2 ~ Time', 'ID', ng=3, B=previous,
        rep=5, maxiter=1, device='cpu', dtype='float64', verbose=False, search_branches=2)
    failures = [row for row in result.rep_diagnostics if 'initialization_error' in row]
    assert len(failures) == 2
    assert all(row['search_branch'] == 'retained' and row['start_strategy'] == 'retained_mode_split'
               for row in failures)
    assert result.optimization_notes['mode_search']['optimized_start_count'] == 3
    assert np.isfinite(result.loglik)


@pytest.mark.parametrize('value', [0, 3, True, 1.5, None])
def test_invalid_branch_controls_fail_before_fitting(value):
    frame, _ = inputs()
    with pytest.raises(ValueError, match='search_branches'):
        module.multlcmm(frame, 'Y1 + Y2 ~ Time', 'ID', search_branches=value)
