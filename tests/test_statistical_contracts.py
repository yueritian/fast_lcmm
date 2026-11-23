"""Regression cases for the October review; authored but not run in that task."""
import math

import numpy as np
import pandas as pd
import pytest
import torch

from fast_lcmm._core import FastLCMM
from fast_lcmm._fit import _covariance_original, _fit_one
from fast_lcmm._lcmm import FastLCMMLink
from fast_lcmm._postfit import hessian_se, predict_y, wald_test
from fast_lcmm._result import FastLCMMResult
from fast_lcmm._spec import validate_formula


def _result(model, beta, ids, probabilities, time_scale=1.0):
    probabilities = np.asarray(probabilities)
    table = pd.DataFrame(probabilities, columns=[f"prob_class{k+1}" for k in range(model.K)])
    table.insert(0, "subject_id", ids)
    table.insert(1, "class", probabilities.argmax(axis=1) + 1)
    config = dict(K=model.K, p=model.p, q=model.q, nwg=model.nwg,
                  idiag=model.idiag, n_classmb=model.n_classmb, cor=model.cor)
    return FastLCMMResult(
        ng=model.K, loglik=0.0, AIC=0.0, BIC=0.0, npm=4, conv=1, niter=0,
        fixef=np.asarray(beta, dtype=float), pprob=table, subject_ids=np.asarray(ids),
        proportions=probabilities.mean(axis=0), fixed_formula="Y ~ Time",
        random_formula="~ 1", _model_kind="hlme", _model_config=config,
        _model_state={k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
        _time_scale=time_scale, _loglik_scale="original",
    )


def test_formula_keeps_quadratic_default_and_rejects_partial_mixture():
    data = pd.DataFrame({"Y": [0], "Time": [0], "Age": [40]})
    assert validate_formula("Y ~ Time + I(Time^2)", None, "~ 1", data, 2)[2] == 2
    for fixed, mixture in [
        ("Y ~ Time + I(Time^2)", "~ Time"),
        ("Y ~ Time + Age", None),
        ("Y ~ poly(Time,2)", None),
        ("Y ~ I(Time^2", None),
        ("Y + Y ~ Time", None),
    ]:
        with pytest.raises(ValueError):
            validate_formula(fixed, mixture, "~ 1", data, 2)


def test_covariance_restores_variance_of_random_trajectory():
    covariance = np.array([[2.0, 0.3], [0.3, 0.8]])
    scale_y, scale_time, time = 7.0, 24.0, 12.0
    original = _covariance_original(covariance, scale_y, scale_time)
    z_scaled, z_original = np.array([1, time / scale_time]), np.array([1, time])
    assert z_original @ original @ z_original == pytest.approx(
        scale_y**2 * (z_scaled @ covariance @ z_scaled))


def test_prediction_uses_raw_time_and_priors_for_unseen_subject():
    model = FastLCMM(K=2, p=2, nwg=False)
    result = _result(model, [[10, 2], [30, -1]], [1, 2], [[1, 0], [0, 1]], time_scale=24)
    result.proportions = np.array([0.25, 0.75])
    predicted = predict_y(result, pd.DataFrame({"ID": [1, 999], "Time": [12, 12]}), "ID", "Time")
    np.testing.assert_allclose(predicted["pred"], [34, 0.25 * 34 + 0.75 * 18])
    assert predicted.loc[1, "class"] == -1


def test_latent_location_constraint_and_estimable_unequal_priors():
    model = FastLCMMLink(K=2, p=2, nwg=False, link="linear", trainable=True).double()
    with torch.no_grad():
        model.beta.copy_(torch.tensor([[3.0, 2.0], [5.0, 4.0]], dtype=torch.float64))
        model.pi_logits.copy_(torch.tensor([math.log(3), 0.0], dtype=torch.float64))
    y = torch.tensor([7.0, 9.0], dtype=torch.float64)
    before = model.link_fn(y)[:, None] - model.beta[:, 0]
    model.canonicalize_location()
    after = model.link_fn(y)[:, None] - model._latent_beta()[:, 0]
    torch.testing.assert_close(before, after)
    assert model._latent_beta()[0, 0] == 0
    assert not model.log_sigma.requires_grad
    torch.testing.assert_close(model._pi(1, None, torch.device("cpu")), torch.tensor([0.75, 0.25], dtype=torch.float64))
    (-torch.log(model._pi(1, None, torch.device("cpu"))[0])).backward()
    assert model.pi_logits.grad.abs().max() > 0


def test_observed_information_matches_balanced_gaussian_solution():
    # A balanced model with analytic ML sigma^2=3 and random variance=1.5.
    # Orthogonal within-subject residuals give an analytic fixed-effect covariance.
    offsets = [-2, -2, -1, -1, 1, 1, 2, 2]
    records = [(i, t, 10 + 2*t + offset + residual)
               for i, offset in enumerate(offsets)
               for t, residual in zip([-1, 0, 1], [1, -2, 1])]
    data = pd.DataFrame(records, columns=["ID", "Time", "Y"])
    model = FastLCMM(K=1, p=2, nwg=False).double()
    with torch.no_grad():
        model.beta.copy_(torch.tensor([[10.0, 2.0]], dtype=torch.float64))
        model.log_sigma.fill_(0.5 * math.log(3))
        model.chol_D.fill_(0.5 * math.log(1.5))
    result = _result(model, [[10, 2]], list(range(8)), np.ones((8, 1)))
    se = hessian_se(result, data, "ID", verbose=False)
    assert se is not None
    np.testing.assert_allclose(se**2, [[2.5/8, 3/16]], rtol=1e-6, atol=1e-8)
    np.testing.assert_allclose(result.fixef_cov[0, 1], 0, atol=1e-8)


def test_wald_contrast_uses_off_diagonal_covariance():
    model = FastLCMM(K=1, p=2, nwg=False)
    result = _result(model, [[1, 2]], [1], [[1]])
    result.fixef_cov = np.array([[1, 0.5], [0.5, 1]])
    test = wald_test(result, np.array([[1.0, -1.0]]))
    assert test["stat"] == pytest.approx(1.0)
    assert test["method"] == "full_observed_covariance"


def test_likelihood_plateau_with_nonzero_score_is_not_convergence(monkeypatch):
    class StationaryOptimizer:
        def __init__(self, *args, **kwargs):
            pass

        def step(self, closure):
            return closure()

        def zero_grad(self):
            pass

    class Quadratic(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.value = torch.nn.Parameter(torch.tensor(1.0))

        def forward(self, *args):
            return self.value.square()

    monkeypatch.setattr(torch.optim, "LBFGS", StationaryOptimizer)
    tensors = dict(X=None, Z=None, y=None, time_obs=None, subject_idx=None, N=1, W=None)
    model = Quadratic()
    _, converged, _ = _fit_one(model, tensors, 8, 1e-5, False, 0, 1)
    assert not converged
    assert model._optimization_diagnostics["max_abs_score"] == 2


def test_natural_spline_predictions_do_not_depend_on_batch_composition():
    from fast_lcmm._spline import SplineBasis
    basis = SplineBasis("ns", df=3).fit(np.linspace(0, 72, 100))
    at_12 = basis.transform(np.array([12.0]))
    with_other_times = basis.transform(np.array([0.0, 12.0, 72.0]))[1:2]
    np.testing.assert_allclose(at_12, with_other_times)


def test_multivariate_random_slope_preserves_identified_latent_variance():
    from fast_lcmm._multlcmm import CommonLatentProcessLCMM
    model = CommonLatentProcessLCMM(K=2, p=2, q=2, M=2)
    with torch.no_grad():
        model.chol_D.copy_(torch.tensor([3.0, 0.25, -0.5]))
    covariance = model._D()
    assert covariance[0, 0] == 1
    assert torch.linalg.eigvalsh(covariance).min() > 0
    covariance.sum().backward()
    assert model.chol_D.grad[0] == 0


def test_legacy_result_cannot_silently_reconstruct_nuisance_parameters():
    from fast_lcmm._state import restore_model
    legacy = FastLCMMResult(ng=1, loglik=0, AIC=0, BIC=0, npm=4, conv=1, niter=0)
    with pytest.raises(ValueError, match="complete fitted model state"):
        restore_model(legacy)


def test_epoce_keeps_class_membership_class_variance_and_correlation():
    from fast_lcmm._postfit import _epoce_loglik
    data = pd.DataFrame({"ID": [1, 1, 2, 2], "Time": [0, 1, 0, 1],
                         "Y": [10, 13, 15, 16], "Age": [1, 1, 2, 2]})
    model = FastLCMM(K=2, p=2, nwg=True, n_classmb=2, cor="BM").double()
    with torch.no_grad():
        model.beta.copy_(torch.tensor([[0., 1.], [2., -1.]], dtype=torch.float64))
        model.classmb_w.copy_(torch.tensor([[0.5, -0.2]], dtype=torch.float64))
        model.log_nwg.fill_(math.log(2))
        model.log_cor_sigma.fill_(math.log(0.5))
    result = _result(model, [[10, 2], [14, -2]], [1, 2], [[.5, .5], [.5, .5]])
    result.classmb_formula = "~ Age"
    result._y_mean, result._y_std = 10., 2.
    result._cor, result._cor_time_col = "BM", "Time"
    X = torch.tensor([[1., 0.], [1., 1.], [1., 0.], [1., 1.]], dtype=torch.float64)
    Z = torch.ones((4, 1), dtype=torch.float64)
    y = torch.tensor([0., 1.5, 2.5, 3.], dtype=torch.float64)
    time = X[:, 1]
    ids = torch.tensor([0, 0, 1, 1])
    W = torch.tensor([[1., 1.], [1., 2.]], dtype=torch.float64)
    expected = float(model.compute_loglik(X, Z, y, time, ids, 2, W, time)) - 4 * math.log(2)
    scored, n_subjects, n_obs = _epoce_loglik(result, data, "ID", "Time", "Y")
    assert (n_subjects, n_obs) == (2, 4)
    assert scored == pytest.approx(expected, abs=1e-8)


def test_shared_link_evaluation_preserves_likelihood_and_parameter_gradients():
    from fast_lcmm._multlcmm import CommonLatentProcessLCMM
    model = CommonLatentProcessLCMM(
        K=3, p=2, q=1, M=2, link_names=["linear", "beta"],
        link_kwargs=[{"trainable": True}, {}],
    ).double()
    time = torch.tensor([0., 1., 0., 1., 0., 1.], dtype=torch.float64)
    X = torch.stack([torch.ones_like(time), time], dim=1)
    Z = torch.ones((6, 1), dtype=torch.float64)
    Y = torch.tensor([[1., 2.], [2., 3.], [3., 4.], [4., 5.], [2., 4.], [3., 6.]], dtype=torch.float64)
    subjects = torch.tensor([0, 0, 1, 1, 2, 2])
    model.fit_links(Y.numpy())
    with torch.no_grad():
        model.beta.copy_(torch.tensor([[0., .1], [.2, -.1], [-.2, .3]], dtype=torch.float64))
    independent = torch.stack([
        model._subject_ll_continuous_links(X, Z, Y, subjects, 3, k)
        for k in range(3)
    ], dim=1)
    reference = torch.logsumexp(independent + torch.log(model._class_probs()), dim=1).sum()
    shared = model.compute_loglik(X, Z, Y, subjects, 3)
    torch.testing.assert_close(shared, reference, rtol=1e-10, atol=1e-10)
    parameters = list(model.parameters())
    ref_gradients = torch.autograd.grad(reference, parameters, allow_unused=True)
    shared_gradients = torch.autograd.grad(shared, parameters, allow_unused=True)
    for reference_gradient, shared_gradient in zip(ref_gradients, shared_gradients):
        if reference_gradient is None:
            assert shared_gradient is None
        else:
            torch.testing.assert_close(shared_gradient, reference_gradient, rtol=1e-8, atol=1e-8)


def test_silent_lcmm_bootstrap_uses_linked_model_and_reports_success(monkeypatch):
    import importlib
    fit_module = importlib.import_module("fast_lcmm._fit")
    lcmm_module = importlib.import_module("fast_lcmm._lcmm")
    calls = {"bootstrap": 0}

    def fitted_start(model, tensors, *args, **kwargs):
        from fast_lcmm._stationarity import polish_stationarity
        with torch.no_grad():
            model.beta[:, 1] = 2/np.sqrt(3) + .02
            model.chol_D.fill_(.5*np.log(.5) + .015)
            model.link_fn.intercept.fill_(10.02)
            model.link_fn.log_scale.fill_(.5*np.log(3) + .01)
        precision = polish_stationarity(model, tensors, 1e-5)
        assert precision['converged']
        model._optimization_diagnostics = precision['diagnostics']
        return precision['loglik'], True, precision['iterations']

    def fitted_bootstrap(model, tensors, *args, **kwargs):
        assert isinstance(model, FastLCMMLink)
        calls["bootstrap"] += 1
        with torch.no_grad():
            model.beta[0, 1] = calls["bootstrap"] / 10
        return -1.0, True, 1

    monkeypatch.setattr(lcmm_module, "_fit_one", fitted_start)
    monkeypatch.setattr(fit_module, "_fit_one", fitted_bootstrap)
    rows = [(i, t, 10+2*t+offset+residual)
            for i, offset in enumerate([-2,-2,-1,-1,1,1,2,2])
            for t, residual in zip([-1,0,1], [1,-2,1])]
    data = pd.DataFrame(rows, columns=['ID', 'Time', 'Y'])
    result = lcmm_module.lcmm(data, "Y ~ Time", "ID", ng=1, rep=1,
                              maxiter=1, n_bootstrap=10, device="cpu", verbose=False)
    assert calls["bootstrap"] == 10
    assert result.bootstrap_diagnostics["successful"] == 10
    assert result.fixef_se is not None and result.fixef_se[0, 1] > 0


def test_explicit_intercept_only_classmb_uses_unconditional_new_subject_priors():
    model = FastLCMM(K=2, p=2, nwg=False)
    result = _result(model, [[10, 2], [30, -1]], [1, 2], [[1, 0], [0, 1]])
    result.classmb_formula = "~ 1"
    # Saved pi logits are zero, hence unconditional probabilities are one half.
    grid = pd.DataFrame({"ID": [99, 100, 101], "Time": [0, 1, 2]})
    prediction = predict_y(result, grid, "ID", "Time")
    np.testing.assert_allclose(prediction["pred"], [20, 20.5, 21])
