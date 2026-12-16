"""Result policies must not depend on truth labels or optimizer claims."""
import importlib
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

from fast_lcmm import FitWarning, FitError, hlme, lcmm, multlcmm, summarytable
from fast_lcmm._selection import CandidateBank, posterior_diagnostics


def add(bank, ll, conv, proportion=.5, rep=1):
    support = posterior_diagnostics(np.tile([proportion, 1-proportion], (10, 1)), 2, .01)
    bank.add(ll, {'id': rep}, conv, 1, rep, support)


def test_converged_result_survives_many_higher_unconverged_starts():
    bank = CandidateBank(keep=2)
    add(bank, -100., True)
    for rep in range(2, 30):
        add(bank, -90.+rep/10, False, rep=rep)
    selected, status, satisfied = bank.choose()
    assert selected.loglik == -100 and selected.converged
    assert len(bank.candidates) <= 8
    diagnostic = bank.report(selected, status, satisfied, {})
    assert diagnostic['unconverged_loglik_gap'] > 0
    assert 'higher_likelihood_unconverged_candidate' in diagnostic['warning_codes']
    assert diagnostic['global_optimum_certified'] is False


def test_highest_loglik_is_explicit_and_does_not_disguise_nonconvergence():
    bank = CandidateBank(selection_policy='highest_loglik')
    add(bank, -100, True)
    add(bank, -90, False)
    chosen, status, satisfied = bank.choose()
    report = bank.report(chosen, status, satisfied, {})
    assert chosen.loglik == -90
    assert report['fit_status'] == 'not_converged'
    assert report['selection_status'] == 'highest_loglik_requested'


def test_rare_class_is_warned_by_default_and_filter_is_opt_in():
    bank = CandidateBank()
    add(bank, -80, True, .005)
    add(bank, -100, True, .3)
    chosen, status, satisfied = bank.choose()
    assert chosen.loglik == -80
    assert 'small_posterior_class' in bank.report(chosen, status, satisfied, {})['warning_codes']
    filtered = CandidateBank(class_support_policy='filter')
    add(filtered, -80, True, .005)
    add(filtered, -100, False, .3)
    chosen, _, satisfied = filtered.choose()
    assert chosen.loglik == -100 and not chosen.converged and satisfied


def test_unsatisfied_filter_has_explicit_fallback_status():
    bank = CandidateBank(class_support_policy='filter')
    add(bank, -80, True, .005)
    chosen, status, satisfied = bank.choose()
    report = bank.report(chosen, status, satisfied, {})
    assert report['numerically_converged']
    assert report['fit_status'] == 'constraint_unsatisfied'
    assert not satisfied


def test_excluded_rare_candidate_does_not_imply_incomplete_filtered_search():
    bank = CandidateBank(class_support_policy='filter')
    add(bank, -80, False, .005)
    add(bank, -100, True, .3)
    chosen, status, satisfied = bank.choose()
    report = bank.report(chosen, status, satisfied, {})
    assert report['best_valid_loglik_seen'] == -80
    assert report['best_eligible_loglik_seen'] == -100
    assert report['unconverged_loglik_gap'] == 0


@pytest.mark.parametrize('pp', [np.array([[np.nan, .5]]), np.array([[.2, .2]]),
    np.array([[-.1, 1.1]]), np.array([]), np.ones((2, 3))])
def test_invalid_posterior_never_enters_candidate_bank(pp):
    bank = CandidateBank()
    bank.add(-1., None, True, 1, 1, posterior_diagnostics(pp, 2, .01))
    with pytest.raises(FitError) as error:
        bank.choose()
    assert len(error.value.candidate_diagnostics) == 1
    assert not error.value.candidate_diagnostics[0]['posterior_valid']


def data():
    offset = np.repeat([-1., -.5, .5, 1.], 3)
    residual = np.tile([-.2, .4, -.2], 4)
    return pd.DataFrame({'ID': np.repeat(np.arange(4), 3), 'Time': np.tile([0., .5, 1.], 4),
                         'Y': offset+residual, 'Y2': .8*offset-residual})


@pytest.mark.parametrize('kind', ['hlme', 'lcmm', 'multlcmm'])
def test_public_fit_rechecks_score_and_emits_warning_when_silent(kind, monkeypatch):
    module = importlib.import_module('fast_lcmm.'+{'hlme': '_fit', 'lcmm': '_lcmm', 'multlcmm': '_multlcmm'}[kind])
    def false_success(model, tensors, *args, **kwargs):
        with torch.no_grad():
            model.beta.fill_(3.)
        model._optimization_diagnostics = {'score_satisfied': True}
        return (-1., True, 1, {}) if kind == 'multlcmm' else (-1., True, 1)
    monkeypatch.setattr(module, '_fit_one', false_success)
    monkeypatch.setattr('fast_lcmm._stationarity.polish_stationarity', lambda *a: None)
    if kind == 'multlcmm':
        monkeypatch.setattr(module, '_lbfgs_loop', lambda *a: (-1., True, 1, ''))
    with pytest.warns(FitWarning, match='not_converged'):
        result = getattr(module, kind)(data(), 'Y + Y2 ~ Time' if kind == 'multlcmm' else 'Y ~ Time',
                                       'ID', rep=1, maxiter=1, device='cpu', verbose=False)
    assert result.conv == 2
    assert not result.numerically_converged
    assert result.fit_status == 'not_converged'
    assert result.fit_diagnostics['max_abs_score'] > 1e-4
    assert result.fit_diagnostics['evaluated_loglik'] != -1.


@pytest.mark.parametrize('kind', ['hlme', 'lcmm', 'multlcmm'])
def test_all_failed_starts_preserve_diagnostics(kind, monkeypatch):
    module = importlib.import_module('fast_lcmm.'+{'hlme': '_fit', 'lcmm': '_lcmm', 'multlcmm': '_multlcmm'}[kind])
    def failure(model, tensors, *args, **kwargs):
        model._optimization_diagnostics = {'error': 'deliberate failure'}
        return (float('nan'), False, 1, {}) if kind == 'multlcmm' else (float('nan'), False, 1)
    monkeypatch.setattr(module, '_fit_one', failure)
    with pytest.raises(FitError) as error:
        getattr(module, kind)(data(), 'Y + Y2 ~ Time' if kind == 'multlcmm' else 'Y ~ Time',
                             'ID', ng=2, rep=2, maxiter=1, device='cpu', verbose=False)
    assert len(error.value.candidate_diagnostics) == 2
    assert all('non-finite' in row['candidate_error'] for row in error.value.candidate_diagnostics)


def test_summarytable_retains_failed_fits_without_recommending_their_bic():
    def model(conv, bic):
        return SimpleNamespace(ng=1, conv=conv, BIC=bic, AIC=bic, loglik=-bic/2,
            npm=1, n_subjects=2, assigned_class=np.array([0, 0]), avg_postprob=1.)
    table = summarytable(model(2, 1), model(1, 100))
    assert len(table) == 2
    assert table.iloc[0].BIC_best == ''
    assert table.iloc[1].BIC_best == '\u2190 best converged'
    assert summarytable(model(2, 1)).BIC_best.iloc[0] == ''
    invalid = model(1, 1)
    invalid.fit_diagnostics = {'class_support_constraint_satisfied': False}
    assert summarytable(invalid, model(1, 100)).BIC_best.iloc[0] == ''


def test_large_finite_total_likelihood_is_not_rejected_by_magnitude():
    module = importlib.import_module('fast_lcmm._multlcmm')
    class LargeLikelihood(torch.nn.Module):
        def forward(self, *args): return torch.tensor(2e8, dtype=torch.float64)
    tensors = dict(X=None, Z=None, Y=None, subject_idx=None, N=1)
    assert module._current_ll(LargeLikelihood(), tensors) == -2e8


def test_invalid_beta_initial_likelihood_is_retained_as_fit_error():
    with pytest.raises(FitError) as error:
        lcmm(data().assign(Y=lambda x: np.tile([0., 1., 0.], 4)), 'Y ~ Time', 'ID',
             ng=1, link='beta', epsY=0., rep=1, maxiter=1, device='cpu', verbose=False)
    assert 'rescale strictly inside' in error.value.candidate_diagnostics[0]['optimizer_error']


def test_nonbeta_clipped_coordinates_cannot_certify_stationarity():
    from fast_lcmm._core import FastLCMM
    from fast_lcmm._link import LinearLink
    from fast_lcmm._multlcmm import CommonLatentProcessLCMM
    from fast_lcmm._fit import _score_diagnostics
    class FlatGuard(torch.nn.Module):
        def __init__(self, guarded):
            super().__init__(); self.guarded = guarded
        def forward(self):
            return sum(0*p.sum() for p in self.guarded.parameters())
    linear = LinearLink(trainable=True).double()
    core = FastLCMM(2, 2).double()
    multi = CommonLatentProcessLCMM(2, 2, 1, 2).double()
    with torch.no_grad():
        linear.log_scale.fill_(-9.)
        core.chol_D.fill_(9.)
        core.pi_logits[0] = -30.
        multi.log_sigma[1] = 9.
    for module in [linear, core, multi]:
        diagnostic = _score_diagnostics(FlatGuard(module), ())
        assert diagnostic['raw_score_satisfied']
        assert diagnostic['numerical_guard_active']
        assert not diagnostic['score_satisfied']


@pytest.mark.parametrize('fitter', [hlme, lcmm, multlcmm])
@pytest.mark.parametrize('controls', [{'selection_policy': 'truth'}, {'class_support_policy': 'hidden'},
    {'min_class_prop': -.01}, {'min_class_prop': True}, {'min_class_prop': float('nan')}])
def test_policies_validate_before_fitting(fitter, controls):
    with pytest.raises(ValueError):
        fitter(data(), 'Y ~ Time', 'ID', **controls)
