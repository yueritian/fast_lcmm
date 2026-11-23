"""Optimizers must not discard better states across staged transitions."""
import importlib

import pytest
import torch

module = importlib.import_module('fast_lcmm._multlcmm')


class QuadraticModel(torch.nn.Module):
    def __init__(self, value=3., nonlinear=False):
        super().__init__()
        self.beta = torch.nn.Parameter(torch.tensor(value, dtype=torch.float64))
        self.link_fns = torch.nn.ModuleList([torch.nn.Linear(1, 1, bias=False).double()])
        with torch.no_grad():
            self.link_fns[0].weight.zero_()
        self.has_non_linear_links = nonlinear

    def forward(self, *args):
        loss = self.beta.square()
        if self.has_non_linear_links:
            loss = loss + (self.link_fns[0].weight-1).square().sum()
        return loss


def tensors():
    return dict(X=None, Z=None, Y=None, subject_idx=None, N=1)


def test_real_adam_retains_intermediate_improvement_after_overshoot():
    model = QuadraticModel()
    done, error = module._adam_warmup(model, tensors(), steps=3, lr=2.)
    assert done == 3 and not error
    diagnostic = model._warmup_diagnostics
    assert diagnostic['warmup_terminal_loglik'] < diagnostic['warmup_best_loglik']
    assert module._current_ll(model, tensors()) > -1.
    assert module._current_ll(model, tensors()) == diagnostic['warmup_best_loglik']


def test_adam_keeps_initial_state_when_every_step_is_worse():
    model = QuadraticModel(value=1.)
    original = {name: value.clone() for name, value in model.state_dict().items()}
    done, error = module._adam_warmup(model, tensors(), steps=2, lr=4.)
    assert done == 2 and not error
    for name, value in model.state_dict().items():
        torch.testing.assert_close(value, original[name], rtol=0, atol=0)


def test_adam_preserves_improvement_on_the_last_step():
    model = QuadraticModel(value=3.)
    done, error = module._adam_warmup(model, tensors(), steps=1, lr=2.)
    assert done == 1 and not error
    assert module._current_ll(model, tensors()) == model._warmup_diagnostics['warmup_terminal_loglik']
    assert module._current_ll(model, tensors()) > -1.01
    assert not model._warmup_diagnostics['warmup_state_restored']


def test_invalid_adam_terminal_preserves_valid_checkpoint_and_error(monkeypatch):
    model = QuadraticModel(value=1.)
    step = torch.optim.Adam.step

    def invalid_step(optimizer, *args, **kwargs):
        result = step(optimizer, *args, **kwargs)
        with torch.no_grad():
            model.beta.fill_(float('nan'))
        return result

    monkeypatch.setattr(torch.optim.Adam, 'step', invalid_step)
    done, error = module._adam_warmup(model, tensors(), steps=1)
    assert done == 1 and error == 'non-finite final warmup state'
    assert torch.isfinite(model.beta) and float(model.beta.detach()) == 1.
    assert model._warmup_diagnostics['warmup_error'] == error


def test_adam_runtime_failure_keeps_best_checkpoint_and_reports_error(monkeypatch):
    model = QuadraticModel(value=1.)

    def failing_step(optimizer, *args, **kwargs):
        with torch.no_grad():
            model.beta.fill_(4.)
        raise RuntimeError('optimizer failure')

    monkeypatch.setattr(torch.optim.Adam, 'step', failing_step)
    done, error = module._adam_warmup(model, tensors(), steps=1)
    assert done == 0 and error == 'optimizer failure'
    assert float(model.beta.detach()) == 1.
    assert model._warmup_diagnostics['warmup_error'] == error


@pytest.mark.parametrize('link_frozen', [False, True])
def test_joint_stage_regression_restores_full_state_without_inheriting_convergence(monkeypatch, link_frozen):
    model = QuadraticModel(nonlinear=True)
    model.link_fns[0].weight.requires_grad_(not link_frozen)
    calls = []

    def optimizer(model, data, maxiter, tol):
        calls.append(maxiter)
        with torch.no_grad():
            model.beta.fill_(.1 if len(calls) == 1 else 2.)
        model._optimization_diagnostics = dict(module._score_diagnostics(model, ()),
                                               likelihood_stable=True, error='')
        return module._current_ll(model, data), True, 1, ''

    def destructive_warmup(model, *args, **kwargs):
        with torch.no_grad():
            model.beta.fill_(4.)
        return 80, ''

    monkeypatch.setattr(module, '_lbfgs_loop', optimizer)
    monkeypatch.setattr(module, '_adam_warmup', destructive_warmup)
    ll, converged, iterations, diagnostic = module._fit_one(model, tensors(), 10, 1e-5)
    assert ll == pytest.approx(-1.01)
    assert not converged and not diagnostic['likelihood_stable']
    assert iterations == 2 and calls == [3, 9]
    assert diagnostic['retained_stage'] == 'fixed_links_lbfgs'
    assert model.link_fns[0].weight.requires_grad == (not link_frozen)
    # A score computed while links were frozen must not certify the restored
    # joint model: the unfreezed link still has a gradient of magnitude two.
    assert diagnostic['max_abs_score'] == pytest.approx(.2 if link_frozen else 2.)


def test_joint_improvement_is_preserved_without_changing_budget(monkeypatch):
    model = QuadraticModel(nonlinear=True)
    calls = []

    def optimizer(model, data, maxiter, tol):
        calls.append(maxiter)
        with torch.no_grad():
            model.beta.fill_(1. if len(calls) == 1 else 0.)
            if len(calls) > 1:
                model.link_fns[0].weight.fill_(1.)
        model._optimization_diagnostics = dict(module._score_diagnostics(model, ()),
                                               likelihood_stable=True, error='')
        return module._current_ll(model, data), True, 1, ''

    monkeypatch.setattr(module, '_lbfgs_loop', optimizer)
    monkeypatch.setattr(module, '_adam_warmup', lambda *args, **kwargs: (80, ''))
    ll, converged, _, diagnostic = module._fit_one(model, tensors(), 10, 1e-5)
    assert ll == 0. and converged and calls == [3, 9]
    assert not diagnostic['stage_state_restored']
    assert diagnostic['retained_stage'] == 'joint_lbfgs'
