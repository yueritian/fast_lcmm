"""Identical components cannot certify a K-class mixture endpoint."""
import importlib

import numpy as np
import pytest
import torch

from fast_lcmm._fit import _score_diagnostics
from fast_lcmm._starts import posterior_trajectory_geometry

module = importlib.import_module('fast_lcmm._multlcmm')


def problem(q=1):
    model = module.CommonLatentProcessLCMM(3, 2, q, 2, link_names=['linear']*2,
        link_kwargs=[{'trainable': True}]*2).double()
    with torch.no_grad():
        model.beta.copy_(torch.tensor([[0., .2], [1., -.1], [0., .2]]))
    time = torch.linspace(0., 1., 12, dtype=torch.float64)
    x = torch.stack([torch.ones_like(time), time], dim=1)
    y = torch.stack([time+.1, .7*time-.2], dim=1)
    tensors = dict(X=x, Z=x[:, :q], Y=y, subject_idx=torch.arange(4).repeat_interleave(3), N=4)
    model._component_split_diagnostics = {'split_parent_component': 0, 'split_source_classes': 2}
    return model, tensors


@pytest.mark.parametrize('q', [1, 2])
def test_identical_components_have_a_flat_prior_split_and_fail_certification(q):
    model, tensors = problem(q)
    call = tuple(tensors[key] for key in ('X', 'Z', 'Y', 'subject_idx', 'N'))
    probabilities = torch.tensor([.2, .3, .5], dtype=torch.float64)
    values = []
    with torch.no_grad():
        for fraction in (.1, .3, .5, .7, .9):
            changed = probabilities.clone()
            changed[0] = .7*fraction
            changed[2] = .7*(1-fraction)
            model.pi_logits.copy_(torch.log(changed/changed[-1]))
            values.append(float(model.compute_loglik(*call)))
    np.testing.assert_allclose(values, values[0], atol=1e-12, rtol=0)
    score = _score_diagnostics(model, call)
    assert ':identical_mixture_components' in score['numerical_guard_reasons']
    assert not score['score_satisfied']
    assert score['numerical_guard_active']


def test_guard_uses_identified_coefficients_and_exact_equality_only():
    model, _ = problem()
    with torch.no_grad():
        model.beta[0, 0] = 99.  # This raw coordinate is fixed to zero by the likelihood.
    assert 'identical_mixture_components' in model.numerical_guard_reasons()
    with torch.no_grad():
        model.beta[2, 0] = 1e-10
    assert 'identical_mixture_components' not in model.numerical_guard_reasons()


def test_duplicate_guard_does_not_disable_split_geometry_or_change_state():
    model, tensors = problem()
    before = {name: value.clone() for name, value in model.state_dict().items()}
    assert posterior_trajectory_geometry(model, tensors, 2) is not None
    for name, value in model.state_dict().items():
        torch.testing.assert_close(value, before[name], atol=0, rtol=0)
    with torch.no_grad():
        model.log_sigma[0] = 9.
    assert posterior_trajectory_geometry(model, tensors, 2) is None
    assert model._trajectory_geometry_diagnostics['skip_reason'] == 'numerical_guard_active'


def test_copied_anchor_cannot_inherit_score_only_convergence(monkeypatch):
    from types import SimpleNamespace
    import pandas as pd
    frame = pd.DataFrame({'ID': np.repeat(np.arange(4), 3),
        'Time': np.tile([0., .5, 1.], 4), 'Y1': np.tile([-.2, .4, -.2], 4),
        'Y2': np.tile([.1, -.2, .1], 4)})
    previous = SimpleNamespace(ng=2, conv=1, loglik=-100.,
        latent_fixef=np.array([[0., .2], [1., -.1]]), proportions=np.array([.4, .6]),
        outcome_intercepts=None, stderr=np.ones(2), ranef_var=np.ones((1, 1)),
        link_params=[{'link': 'linear', 'intercept': 0., 'scale': 1.}]*2)
    def score(model, call, **kwargs):
        # Emulate a satisfied raw score after floating-point component drift.
        return dict(max_abs_score=1e-6, score_tol=1e-4, raw_score_satisfied=True,
            score_satisfied=True, evaluated_loglik=-float(model(*call).detach()),
            numerical_guard_active=False, numerical_guard_reasons=[])
    monkeypatch.setattr('fast_lcmm._fit._score_diagnostics', score)
    monkeypatch.setattr(module, '_score_diagnostics', score)
    monkeypatch.setattr(module, '_fit_one', lambda m, t, *a, **kw:
                        (module._current_ll(m, t), True, 1, {}))
    monkeypatch.setattr(module, '_lbfgs_loop', lambda m, t, *a:
                        (module._current_ll(m, t), True, 1, ''))
    monkeypatch.setattr('fast_lcmm._stationarity.polish_stationarity', lambda *args:
                        {'converged': False, 'precision_positive_information': False})
    result = module.multlcmm(frame, 'Y1 + Y2 ~ Time', 'ID', ng=3, B=previous,
        rep=1, maxiter=1, device='cpu', dtype='float64', verbose=False)
    assert result.conv == 2
    assert result.rep_diagnostics[0]['requires_information_certificate']
    assert not result.rep_diagnostics[0]['verified_converged']
    assert not result.fit_diagnostics['precision_certified']
