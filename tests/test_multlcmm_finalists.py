"""Regression tests for refinement, class support and beta start coverage."""
import importlib

import numpy as np
import pandas as pd
import pytest
import torch


module = importlib.import_module("fast_lcmm._multlcmm")


def balanced_data():
    offset = np.repeat([-1., -.5, .5, 1.], 3)
    residual = np.tile([-.2, .4, -.2], 4)
    return pd.DataFrame({"ID": np.repeat(np.arange(4), 3),
                         "Time": np.tile([0., .5, 1.], 4),
                         "Y1": offset + residual,
                         "Y2": .8 * offset - residual})


def test_unsupported_start_still_gets_refinement_and_can_recover(monkeypatch):
    # Identical components make posterior proportions equal the class prior.
    # Only final refinement can move this deliberately tiny class past the guard.
    def unfinished(model, tensors, *args, **kwargs):
        with torch.no_grad():
            model.beta.zero_()
            model.pi_logits.copy_(torch.tensor([-10., 0.], dtype=model.beta.dtype))
        return module._current_ll(model, tensors), False, 1, {}

    calls = []

    def recovery(model, tensors, *args):
        calls.append(True)
        with torch.no_grad():
            model.pi_logits.zero_()
        return module._current_ll(model, tensors), True, 1, ""

    monkeypatch.setattr(module, "_fit_one", unfinished)
    monkeypatch.setattr(module, "_lbfgs_loop", recovery)
    monkeypatch.setattr("fast_lcmm._stationarity.polish_stationarity", lambda *args: None)
    result = module.multlcmm(balanced_data(), "Y1 + Y2 ~ Time", "ID", ng=2,
                             rep=1, maxiter=1, device="cpu", dtype="float64", verbose=False, class_support_policy="filter")
    assert calls
    # Recovery repaired class support only. The fake optimizer's True flag
    # must not override a nonzero score at the actual returned state.
    assert result.conv == 2
    assert result.optimization_notes["selection_status"] == "no_converged_candidate"
    assert result.optimization_notes["class_support_satisfied"]
    np.testing.assert_allclose(result.pprob.filter(like="prob_class"), .5)


def test_second_finalist_can_overtake_initial_best(monkeypatch):
    initial_ll = []

    def unfinished(model, tensors, *args, **kwargs):
        with torch.no_grad():
            model.beta.zero_()
            for link in model.link_fns:
                link.intercept.fill_(.2 if not initial_ll else 3.)
        ll = module._current_ll(model, tensors)
        initial_ll.append(ll)
        return ll, False, 1, {}

    def refine(model, tensors, *args):
        if float(model.link_fns[0].intercept.detach()) > 1:
            with torch.no_grad():
                for link in model.link_fns:
                    link.intercept.zero_()
        return module._current_ll(model, tensors), False, 1, ""

    monkeypatch.setattr(module, "_fit_one", unfinished)
    monkeypatch.setattr(module, "_lbfgs_loop", refine)
    monkeypatch.setattr("fast_lcmm._stationarity.polish_stationarity", lambda *args: None)
    result = module.multlcmm(balanced_data(), "Y1 + Y2 ~ Time", "ID", ng=1,
                             rep=2, maxiter=1, device="cpu", dtype="float64", verbose=False)
    assert initial_ll[0] > initial_ll[1]
    assert result.loglik > max(initial_ll)
    assert result.optimization_notes["refined_finalists"] == 2
    assert result.rep_diagnostics[-1]["source_rep"] == 2


def test_each_finalist_preserves_precision_skip_diagnostics(monkeypatch):
    def unfinished(model, tensors, *args, **kwargs):
        return module._current_ll(model, tensors), False, 1, {}
    monkeypatch.setattr(module, '_fit_one', unfinished)
    monkeypatch.setattr(module, '_lbfgs_loop', lambda m, t, *a: (module._current_ll(m, t), False, 1, ''))
    skipped = {'precision_polish': 'skipped_curvature_work_limit',
               'precision_curvature_work_estimate': 30_000_000,
               'precision_curvature_work_limit': 20_000_000}
    monkeypatch.setattr('fast_lcmm._stationarity.polish_stationarity', lambda *a: dict(skipped))
    result = module.multlcmm(balanced_data(), 'Y1 + Y2 ~ Time', 'ID', ng=1,
        rep=2, maxiter=1, n_finalists=2, device='cpu', dtype='float64', verbose=False)
    rows = [row for row in result.rep_diagnostics if row['start_strategy'] == 'polish_finalist']
    assert len(rows) == 2
    for row in rows:
        assert all(row[key] == value for key, value in skipped.items())
        assert not row['precision_certified']
    assert not result.fit_diagnostics['precision_certified']
    assert not result.optimization_notes['precision_certified']


def test_guard_failure_is_reported_separately_from_optimizer_convergence(monkeypatch):
    def degenerate(model, tensors, *args, **kwargs):
        with torch.no_grad():
            model.beta.zero_()
            model.pi_logits.copy_(torch.tensor([-10., 0.], dtype=model.beta.dtype))
        return module._current_ll(model, tensors), True, 1, {}

    monkeypatch.setattr(module, "_fit_one", degenerate)
    monkeypatch.setattr(module, "_lbfgs_loop", lambda m, t, *a: (module._current_ll(m, t), True, 1, ""))
    monkeypatch.setattr("fast_lcmm._stationarity.polish_stationarity", lambda *args: None)
    result = module.multlcmm(balanced_data(), "Y1 + Y2 ~ Time", "ID", ng=2,
                             rep=1, maxiter=1, device="cpu", dtype="float64", verbose=False)
    assert result.conv == 2
    assert not result.optimization_notes["class_support_satisfied"]
    assert result.optimization_notes["selection_status"] == "no_converged_candidate"
    assert result.optimization_notes["refined_finalists"] == 1


def test_beta_defaults_diversify_but_explicit_requests_are_preserved():
    from types import SimpleNamespace
    base = SimpleNamespace(ng=1, link_params=[{"link": "linear"}, {"link": "beta"}])
    strategies, requested = module._normalize_start_strategies(None)
    effective = module._resolve_effective_start_strategies(strategies, requested, base, 2)
    assert "marker_trajectory_kmeans" in effective
    assert "lcmm_gridsearch_like_wide" in effective
    strategies, requested = module._normalize_start_strategies("lcmm_gridsearch_like")
    assert module._resolve_effective_start_strategies(strategies, requested, base, 2) == strategies


@pytest.mark.parametrize('all_failed', [False, True])
def test_numeric_initialization_failure_does_not_erase_other_starts(monkeypatch, all_failed):
    from types import SimpleNamespace
    from fast_lcmm import FitError
    def init(model, previous, tensors, **kwargs):
        if all_failed: raise FloatingPointError('unrepresentable initialization')
    def bad_jitter(*args): raise FloatingPointError('unrepresentable initialization')
    monkeypatch.setattr(module, '_init_from_prev', init)
    monkeypatch.setattr(module, '_jitter_from_previous', bad_jitter)
    base = SimpleNamespace(ng=1, conv=2, loglik=-100., link_params=[])
    controls = dict(data=balanced_data(), fixed='Y1 + Y2 ~ Time', subject='ID', ng=2,
                    rep=2, maxiter=1, B=base, dtype='float64', device='cpu', verbose=False)
    if all_failed:
        with pytest.raises(FitError) as caught: module.multlcmm(**controls)
        assert len(caught.value.candidate_diagnostics) == 2
        assert all('initialization_error' in row for row in caught.value.candidate_diagnostics)
    else:
        result = module.multlcmm(**controls)
        assert np.isfinite(result.loglik)
        assert len(result.rep_logliks) == 2
        assert result.rep_logliks[1] == -np.inf
        assert result.rep_diagnostics[1]['initialization_error'] == 'unrepresentable initialization'


def test_beta_mixture_initialization_does_not_use_one_class_only_sampler():
    from types import SimpleNamespace
    base = SimpleNamespace(ng=2, link_params=[{'link': 'linear'}, {'link': 'beta'}])
    strategies, requested = module._normalize_start_strategies(None)
    effective = module._resolve_effective_start_strategies(strategies, requested, base, 3)
    assert not any(module._is_full_vector_minit_strategy(s) for s in effective)


@pytest.mark.parametrize('split_rank', range(6))
def test_previous_mixture_expansion_preserves_its_likelihood(split_rank):
    from types import SimpleNamespace
    tensors = module._prepare_multivariate(balanced_data(), "Y1 + Y2 ~ Time", "ID",
        "~ 1", torch.device("cpu"), tensor_dtype=torch.float64, standardize_y=False)
    original = module.CommonLatentProcessLCMM(3, 2, 1, 2, link_names=["linear"] * 2,
        link_kwargs=[{"trainable": True}] * 2).double()
    with torch.no_grad():
        original.beta.copy_(torch.tensor([[0., .2], [1., -.1], [-.6, .4]]))
        original.pi_logits.copy_(torch.tensor(np.log([.2 / .5, .3 / .5, 1.])))
        original.log_sigma.copy_(torch.tensor([-.2, .3]))
    previous = SimpleNamespace(ng=3, latent_fixef=original._latent_beta().detach().numpy(),
        outcome_intercepts=None, stderr=original.log_sigma.exp().detach().numpy(),
        ranef_var=np.ones((1, 1)), proportions=original._class_probs().detach().numpy(),
        link_params=[{"link": "linear", "intercept": float(link.intercept.detach()),
                      "scale": float(link._scale().detach())} for link in original.link_fns])
    expanded = module.CommonLatentProcessLCMM(5, 2, 1, 2, link_names=["linear"] * 2,
        link_kwargs=[{"trainable": True}] * 2).double()
    module._init_from_prev(expanded, previous, tensors, split_rank=split_rank)
    np.testing.assert_allclose(module._current_ll(expanded, tensors),
                               module._current_ll(original, tensors), atol=1e-10, rtol=0)
    assert all(expanded._class_probs().detach().numpy() > .01)
    assert expanded._component_split_diagnostics['split_parent_component'] == [2,1,0][split_rank % 3]
    parent = expanded._component_split_diagnostics['split_parent_component']
    torch.testing.assert_close(expanded.beta[3],original.beta[parent],atol=0,rtol=0)


def test_tiny_split_prior_remains_a_reported_numerical_guard():
    from types import SimpleNamespace
    tensors = module._prepare_multivariate(balanced_data(),'Y1 + Y2 ~ Time','ID','~ 1',
        torch.device('cpu'),tensor_dtype=torch.float64,standardize_y=False)
    previous = SimpleNamespace(ng=2, latent_fixef=np.array([[0.,.2],[1.,-.1]]),
        outcome_intercepts=None, stderr=np.ones(2), ranef_var=np.ones((1,1)),
        proportions=np.array([1.-1e-12,1e-12]),
        link_params=[{'link':'linear','intercept':0.,'scale':1.}]*2)
    expanded = module.CommonLatentProcessLCMM(4,2,1,2,link_names=['linear']*2,
        link_kwargs=[{'trainable':True}]*2).double()
    module._init_from_prev(expanded,previous,tensors,split_rank=1)
    assert expanded._component_split_diagnostics['split_prior_floor_active']
    assert 'class_prior_floor' in expanded.numerical_guard_reasons()


def test_fixed_parameter_diagnostic_defaults_to_double_precision():
    from types import SimpleNamespace
    data = balanced_data()
    tensors = module._prepare_multivariate(data, 'Y1 + Y2 ~ Time', 'ID', '~ 1',
        torch.device('cpu'), tensor_dtype=torch.float64, standardize_y=False)
    model = module.CommonLatentProcessLCMM(2, 2, 1, 2, link_names=['linear']*2,
        link_kwargs=[{'trainable': True}]*2).double()
    with torch.no_grad():
        model.beta.copy_(torch.tensor([[0., .2], [1., -.1]]))
        model.pi_logits.copy_(torch.tensor(np.log([.3/.7, 1.])))
    previous = SimpleNamespace(ng=2, fixed_formula='Y1 + Y2 ~ Time', random_formula='~ 1',
        latent_fixef=model._latent_beta().detach().numpy(), outcome_intercepts=None,
        stderr=model.log_sigma.exp().detach().numpy(), ranef_var=np.ones((1, 1)),
        proportions=model._class_probs().detach().numpy(), npm=10,
        link_params=[{'link': 'linear', 'intercept': float(link.intercept.detach()),
                      'scale': float(link._scale().detach())} for link in model.link_fns])
    diagnostic = module.multlcmm_likelihood_diagnostic(data, previous, device='cpu')
    assert diagnostic['dtype'] == 'float64'
    np.testing.assert_allclose(diagnostic['loglik'], module._current_ll(model, tensors),
                               atol=1e-7, rtol=0)
    assert module.multlcmm_likelihood_diagnostic(data, previous, device='cpu',
        dtype='float32')['dtype'] == 'float32'


@pytest.mark.parametrize("controls", [{"n_finalists": 0}, {"n_finalists": True},
                                      {"min_class_prop": -.01}, {"min_class_prop": .5},
                                      {"min_class_prop": float("nan")}])
def test_invalid_search_controls_fail_before_fitting(controls):
    with pytest.raises(ValueError):
        module.multlcmm(balanced_data(), "Y1 + Y2 ~ Time", "ID", ng=2, **controls)


@pytest.mark.parametrize('mode', ['unknown', None, []])
def test_invalid_beta_jitter_mode_fails_before_fit(mode):
    with pytest.raises(ValueError, match='beta_start_jitter'):
        module.multlcmm(balanced_data(), 'Y1 + Y2 ~ Time', 'ID', beta_start_jitter=mode)


def test_explicit_median_jitter_requires_previous_beta_fit():
    with pytest.raises(ValueError, match='requires B'):
        module.multlcmm(balanced_data(), 'Y1 + Y2 ~ Time', 'ID', ng=2,
                       link=['linear', 'beta'], beta_start_jitter='median')

