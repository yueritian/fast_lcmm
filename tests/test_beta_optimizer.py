import numpy as np
import pandas as pd
import pytest
import torch

from fast_lcmm._beta_optimizer import BetaCoordinates
from fast_lcmm._multlcmm import CommonLatentProcessLCMM, _prepare_multivariate


def problem(alpha=.006, beta=.98, scale=.0001):
    rng = np.random.default_rng(523817)
    n, t = 12, 4
    data = pd.DataFrame({'ID': np.repeat(np.arange(n), t),
        'Time': np.tile(np.linspace(0, 1, t), n),
        'Y': rng.normal(size=n*t), 'Y2': rng.uniform(10, 90, size=n*t)})
    tensors = _prepare_multivariate(data, 'Y + Y2 ~ Time', 'ID', '~ 1', torch.device('cpu'),
        tensor_dtype=torch.float64, standardize_y=False)
    model = CommonLatentProcessLCMM(2, 2, 1, 2, link_names=['linear', 'beta'],
        link_kwargs=[{'trainable': True}, {'epsY': .5}]).double()
    model.fit_links(data[['Y', 'Y2']].to_numpy())
    with torch.no_grad():
        link = model.link_fns[1]
        link.beta1.fill_(np.log(alpha/beta)); link.beta2.fill_(-np.log(alpha+beta))
        link.beta3.fill_(.997); link.log_beta4.fill_(np.log(scale))
    return model, tensors


def test_positive_information_keeps_exact_newton_direction():
    from fast_lcmm._beta_optimizer import _beta_curvature_direction
    hessian = torch.tensor([[4., 1.], [1., 2.]], dtype=torch.float64)
    gradient = torch.tensor([2., -1.], dtype=hessian.dtype)
    step, diagnostic = _beta_curvature_direction(hessian, gradient)
    torch.testing.assert_close(step, torch.linalg.solve(hessian, gradient), atol=1e-14, rtol=1e-14)
    assert diagnostic['positive_information'] and diagnostic['curvature_damping'] == 0.


@pytest.mark.parametrize('hessian', [[[1., 1.], [1., 1.]], [[1., 2.], [2., 1.]]])
def test_damping_provides_descent_without_certifying_singular_or_indefinite_information(hessian):
    from fast_lcmm._beta_optimizer import _beta_curvature_direction
    hessian = torch.tensor(hessian, dtype=torch.float64)
    gradient = torch.tensor([1., -1.], dtype=hessian.dtype)
    step, diagnostic = _beta_curvature_direction(hessian, gradient)
    assert bool(torch.isfinite(step).all()) and float(gradient@step) > 0.
    assert not diagnostic['positive_information']
    assert diagnostic['curvature_damping'] > 0.
    assert diagnostic['scaled_min_information_eigenvalue'] <= diagnostic['information_threshold']
    # Backtracking -step lowers the original quadratic objective; the shift
    # is an optimizer metric, not an added penalty in the likelihood.
    rate = 1e-6
    assert float(-rate*(gradient@step)+.5*rate**2*(step@hessian@step)) < 0.


@pytest.mark.parametrize('curvature,limited', [(100., False), (1e20, True)])
def test_location_resolution_diagnostic_uses_actual_ulp_and_conditional_curvature(curvature, limited):
    from fast_lcmm._beta_optimizer import _beta_location_resolution
    from fast_lcmm._link import BetaLink
    class LocationQuadratic(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.link = BetaLink().double()
            with torch.no_grad():
                self.link.beta3.fill_(.99999998)
        def forward(self):
            return .5*curvature*(self.link.beta3-.9).square()
    model = LocationQuadratic()
    before = {name: value.clone() for name, value in model.state_dict().items()}
    detail, = _beta_location_resolution(model, (), 1e-4)
    assert detail['beta3_curvature'] == pytest.approx(curvature)
    assert detail['estimated_conditional_score_step_per_ulp'] == pytest.approx(curvature*np.spacing(.99999998))
    assert detail['conditional_resolution_limited'] == limited
    for name, value in model.state_dict().items():
        torch.testing.assert_close(value, before[name], rtol=0, atol=0)


@pytest.mark.parametrize('loss,score,preferred', [
    (49., 1000., True), (50.-np.spacing(50.), 1000., False),
    (50.+1e-9, 1., True), (50.+1e-7, 1., False), (float('nan'), 1., False)])
def test_rounding_plateau_never_overrides_better_score_for_an_insignificant_likelihood_gain(loss, score, preferred):
    from fast_lcmm._beta_optimizer import _prefer_beta_precision_candidate
    assert _prefer_beta_precision_candidate(loss, score, 50., 10., 1e-8) == preferred


@pytest.mark.parametrize('alpha,beta,scale', [(.006, .98, .0001), (2., 5., .2), (5., .01, .001)])
def test_optimizer_coordinates_preserve_canonical_state_and_likelihood(alpha, beta, scale):
    model, tensors = problem(alpha, beta, scale)
    chart = BetaCoordinates(model, tensors)
    restored = chart.parameters(chart.initial)
    for name, parameter in model.named_parameters():
        torch.testing.assert_close(restored[name], parameter, atol=2e-15, rtol=2e-15)
    torch.testing.assert_close(chart.objective(chart.initial), model(*chart.call), atol=2e-8, rtol=1e-13)


def test_centered_coordinates_have_correct_chain_rule_and_finite_difference_score():
    model, tensors = problem(2., 5., .2)
    chart = BetaCoordinates(model, tensors)
    point = chart.initial.detach().requires_grad_(True)
    gradient = torch.autograd.grad(chart.objective(point), point)[0]
    index = chart.names.index('link_fns.1.beta3[0]')
    canonical = torch.autograd.grad(model(*chart.call), model.link_fns[1].beta3)[0]
    torch.testing.assert_close(gradient[index], -model.link_fns[1]._scale()*canonical, atol=1e-9, rtol=1e-12)
    for index in [index, chart.names.index('link_fns.1.beta1[0]'), chart.names.index('link_fns.1.log_beta4[0]')]:
        step = torch.zeros_like(point); step[index] = 1e-5
        difference = (chart.objective(point+step)-chart.objective(point-step))/(2e-5)
        torch.testing.assert_close(gradient[index], difference, atol=1e-5, rtol=1e-7)


def test_fixed_beta_location_and_identification_coordinates_remain_fixed():
    model, tensors = problem()
    model.link_fns[1].beta3.requires_grad_(False)
    chart = BetaCoordinates(model, tensors)
    candidate = chart.initial+.01
    mapped = chart.parameters(candidate)
    torch.testing.assert_close(mapped['link_fns.1.beta3'], model.link_fns[1].beta3)
    torch.testing.assert_close(mapped['beta'][0, 0], model.beta[0, 0])
    torch.testing.assert_close(mapped['pi_logits'][-1], model.pi_logits[-1])
    torch.testing.assert_close(mapped['chol_D'], model.chol_D)


def test_coordinate_construction_never_changes_model_or_uses_truth_columns():
    model, tensors = problem()
    before = {name: value.clone() for name, value in model.state_dict().items()}
    chart = BetaCoordinates(model, tensors, max_parameters=1)
    assert not chart.allowed
    chart.objective(chart.initial)
    for name, value in model.state_dict().items(): torch.testing.assert_close(value, before[name], rtol=0, atol=0)


def test_covariance_difference_respects_tiny_positive_scale_and_restores_exact_state(monkeypatch):
    from fast_lcmm._multlcmm import _estimate_lcmm_gridsearch_like_source_covariance
    model, tensors = problem(scale=2e-12)
    with torch.no_grad():
        model.beta[0, 0] = .37
        model.pi_logits[0] = .28
    before = {name: value.clone() for name, value in model.state_dict().items()}
    scales = []

    def likelihood(*args):
        scales.append(float(model.link_fns[1]._scale().detach()))
        return sum(p.square().sum() for p in model.parameters())

    monkeypatch.setattr(model, 'forward', likelihood)
    mean, covariance, names = _estimate_lcmm_gridsearch_like_source_covariance(model, tensors)
    assert covariance.shape == (mean.size, mean.size) and np.isfinite(covariance).all()
    assert min(scales) > 0
    assert max(scales) < 2.001e-12
    assert model._start_covariance_diagnostics['invalid_trials'] == 0
    for name, value in model.state_dict().items(): torch.testing.assert_close(value, before[name], rtol=0, atol=0)


def test_covariance_invalid_trial_returns_documented_fallback_and_restores_state(monkeypatch):
    from fast_lcmm._multlcmm import _estimate_lcmm_gridsearch_like_source_covariance
    model, tensors = problem(scale=2e-12)
    before = {name: value.clone() for name, value in model.state_dict().items()}
    calls = []

    def invalid_trial(*args):
        calls.append(True)
        if len(calls) > 1: raise FloatingPointError('invalid beta trial')
        return torch.tensor(1., dtype=torch.float64)

    monkeypatch.setattr(model, 'forward', invalid_trial)
    mean, covariance, names = _estimate_lcmm_gridsearch_like_source_covariance(model, tensors)
    assert np.isfinite(covariance).all()
    assert model._start_covariance_diagnostics['method'] == 'diagonal_approximation'
    assert model._start_covariance_diagnostics['invalid_trials'] > 0
    for name, value in model.state_dict().items(): torch.testing.assert_close(value, before[name], rtol=0, atol=0)


@pytest.mark.parametrize('exhaust', [False, True])
def test_joint_minit_draw_rejects_negative_beta_scale_without_clipping(monkeypatch, exhaust):
    import importlib
    module = importlib.import_module('fast_lcmm._multlcmm')
    model, tensors = problem(scale=2e-12)
    calls = []
    def draw(mean, covariance):
        calls.append(True)
        candidate = mean.copy()
        # Full-vector starts put class slopes before all marker parameters;
        # beta4 is the final coordinate for this linear/beta model.
        if exhaust or len(calls) == 1: candidate[-1] = -1.
        else: candidate[-1] = 3e-12
        return candidate
    monkeypatch.setattr(module, '_sample_mvn_vector', draw)
    module._apply_lcmm_gridsearch_like_full_vector_start(model, tensors,
        np.zeros(model.p), np.eye(model.p)*.01)
    assert len(calls) == (32 if exhaust else 2)
    assert model._start_sampler_diagnostics['start_draw_fallback_to_mean'] == exhaust
    np.testing.assert_allclose(float(model.link_fns[1]._scale().detach()), 2e-12 if exhaust else 3e-12, rtol=1e-13, atol=0)


@pytest.mark.parametrize('failure_stage', ['coordinates', 'objective'])
def test_refinement_numeric_failure_preserves_original_candidate(monkeypatch, failure_stage):
    from fast_lcmm._beta_optimizer import polish_beta_stationarity
    model, tensors = problem(2., 5., .2)
    before = {name: value.clone() for name, value in model.state_dict().items()}
    initial_loglik = -float(model(tensors['X'], tensors['Z'], tensors['Y'], tensors['subject_idx'], tensors['N']).detach())
    def invalid(*args, **kwargs): raise FloatingPointError('invalid optimizer coordinates')
    if failure_stage == 'coordinates': monkeypatch.setattr(BetaCoordinates, '__init__', invalid)
    else: monkeypatch.setattr(BetaCoordinates, 'objective', invalid)
    result = polish_beta_stationarity(model, tensors, 1e-5)
    assert not result['converged']
    assert 'invalid optimizer coordinates' in result['diagnostics']['precision_polish_error']
    assert result['loglik'] == initial_loglik
    for name, value in model.state_dict().items(): torch.testing.assert_close(value, before[name], rtol=0, atol=0)


@pytest.mark.parametrize('scale', [.2, 1e-6])
def test_beta_shape_jitter_keeps_location_perturbation_on_latent_scale(monkeypatch, scale):
    import importlib
    module = importlib.import_module('fast_lcmm._multlcmm')
    model, tensors = problem(2., 5., scale)
    link = model.link_fns[1]
    reference = tensors['Y'][:, 1].median().reshape(1)
    before = link(reference).detach().clone()
    monkeypatch.setattr(module, '_randn_like_cpu', lambda parameter: torch.ones_like(parameter))
    assert module._jitter_from_previous(model, tensors, 'median') == 'training_median_beta_link'
    torch.testing.assert_close(link(reference), before+.8, atol=2e-8, rtol=1e-13)
    np.testing.assert_allclose(float(link._scale().detach()), scale*np.exp(2.5), rtol=1e-14)


def test_curvature_work_limit_does_not_evaluate_large_problem_or_mutate_state(monkeypatch):
    import importlib
    module = importlib.import_module('fast_lcmm._multlcmm')
    from fast_lcmm._beta_optimizer import polish_beta_stationarity
    model, tensors = problem(2., 5., .2)
    # Expanded view represents a large workload without allocating that table.
    tensors['Y'] = tensors['Y'][:1].expand(200_000, 2)
    before = {name: value.clone() for name, value in model.state_dict().items()}
    def forbidden(*args): raise AssertionError('large likelihood must not be evaluated for curvature')
    monkeypatch.setattr(model, 'forward', forbidden)
    result = polish_beta_stationarity(model, tensors, 1e-5)
    assert result['precision_polish'] == 'skipped_curvature_work_limit'
    assert model._optimization_diagnostics['precision_polish'] == 'skipped_curvature_work_limit'
    assert not model._optimization_diagnostics['precision_certified']
    mean, covariance, names = module._estimate_lcmm_gridsearch_like_source_covariance(model, tensors)
    assert covariance.shape == (mean.size, mean.size)
    assert model._start_covariance_diagnostics['fallback_reason'] == 'curvature_work_limit'
    for name, value in model.state_dict().items(): torch.testing.assert_close(value, before[name], rtol=0, atol=0)


def test_default_jitter_preserves_existing_canonical_parameter_stream(monkeypatch):
    import importlib
    module = importlib.import_module('fast_lcmm._multlcmm')
    model, tensors = problem(2., 5., .2)
    before = {name: value.detach().clone() for name, value in model.named_parameters()}
    monkeypatch.setattr(module, '_randn_like_cpu', lambda parameter: torch.ones_like(parameter))
    assert module._jitter_from_previous(model, tensors) == 'canonical_parameters'
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad: continue
        scale = .1
        if name == 'pi_logits': scale = .15
        elif 'log_beta4' in name: scale = 2.5
        elif 'link_fns' in name and 'intercept' in name: scale = 5.
        elif 'link_fns' in name and 'log_scale' in name: scale = 2.
        elif 'link_fns' in name: scale = .8
        torch.testing.assert_close(parameter, before[name]+scale, rtol=0, atol=0)


class ResolutionCoupledQuadratic(torch.nn.Module):
    def __init__(self, penalty=0., guarded=False):
        super().__init__()
        from fast_lcmm._link import BetaLink
        self.link = BetaLink().double()
        self.nuisance = torch.nn.Parameter(torch.tensor(0., dtype=torch.float64))
        self.guarded = guarded
        self.penalty = penalty
        with torch.no_grad(): self.link.beta3.fill_(.99999998)

    def forward(self):
        residual = self.link.beta3+.01*self.nuisance-1.
        return .5*1e20*residual.square()+.5*self.penalty*self.nuisance.square()

    def numerical_guard_reasons(self):
        return ['synthetic_guard'] if self.guarded else []


def test_representable_nuisance_correction_reduces_actual_full_score_without_changing_location():
    from fast_lcmm._beta_optimizer import _beta_rounding_score_polish
    from fast_lcmm._fit import _score_diagnostics
    model = ResolutionCoupledQuadratic()
    location = model.link.beta3.detach().clone()
    before = _score_diagnostics(model, ())
    diagnostic = _beta_rounding_score_polish(model, (), 1e-10)
    after = _score_diagnostics(model, ())
    assert after['max_abs_score'] < before['max_abs_score']
    assert after['evaluated_loglik'] >= before['evaluated_loglik']-1e-10
    torch.testing.assert_close(model.link.beta3, location, atol=0, rtol=0)
    assert diagnostic['precision_rounding_score_trace']
    assert 'precision_certified' not in diagnostic


@pytest.mark.parametrize('penalty,guarded', [(1e26, False), (0., True)])
def test_rounding_correction_rejects_worse_full_likelihood_or_guarded_candidate(penalty, guarded):
    from fast_lcmm._beta_optimizer import _beta_rounding_score_polish
    model = ResolutionCoupledQuadratic(penalty, guarded)
    before = {name:p.clone() for name,p in model.state_dict().items()}
    diagnostic = _beta_rounding_score_polish(model, (), 1e-10)
    assert not diagnostic['precision_rounding_score_trace']
    for name,p in model.state_dict().items():
        torch.testing.assert_close(p, before[name], atol=0, rtol=0)


def test_rounding_correction_skips_ordinary_scale_and_preserves_unused_parameters():
    from fast_lcmm._beta_optimizer import _beta_rounding_score_polish
    model, tensors = problem(2., 5., .2)
    before = {name:p.clone() for name,p in model.state_dict().items()}
    call = tuple(tensors[k] for k in ('X','Z','Y','subject_idx','N'))
    diagnostic = _beta_rounding_score_polish(model, call, 1e-10)
    assert not diagnostic['precision_rounding_score_trace']
    for name,p in model.state_dict().items():
        torch.testing.assert_close(p, before[name], atol=0, rtol=0)


def test_rounding_candidate_exception_preserves_state_and_records_attempts(monkeypatch):
    from fast_lcmm._beta_optimizer import _beta_rounding_score_polish
    model = ResolutionCoupledQuadratic()
    before = {name:p.clone() for name,p in model.state_dict().items()}
    original = model.forward
    def failed_candidate():
        if float(model.nuisance.detach()) != 0:
            raise FloatingPointError('invalid nuisance proposal')
        return original()
    monkeypatch.setattr(model,'forward',failed_candidate)
    diagnostic = _beta_rounding_score_polish(model, (), 1e-10)
    assert 'invalid nuisance proposal' in diagnostic['precision_rounding_score_errors']
    assert diagnostic['precision_rounding_score_candidates_attempted'] == 1
    assert diagnostic['precision_rounding_score_model_evaluations'] >= 3
    for name,p in model.state_dict().items():
        torch.testing.assert_close(p, before[name], atol=0, rtol=0)


def test_rounding_correction_preserves_fixed_latent_intercept_and_class_reference():
    from fast_lcmm._beta_optimizer import _beta_rounding_score_polish
    class IdentifiedQuadratic(ResolutionCoupledQuadratic):
        def __init__(self):
            super().__init__()
            self.nuisance.requires_grad_(False)
            self.beta = torch.nn.Parameter(torch.tensor([[.2,0.]], dtype=torch.float64))
            self.pi_logits = torch.nn.Parameter(torch.tensor([.3,.7], dtype=torch.float64))
        def forward(self):
            residual = self.link.beta3+.01*self.beta.sum()-1.002
            return .5*1e20*residual.square()
    model = IdentifiedQuadratic()
    intercept = model.beta[0,0].detach().clone()
    prior = model.pi_logits.detach().clone()
    diagnostic = _beta_rounding_score_polish(model, (), 1e-10)
    assert diagnostic['precision_rounding_score_trace']
    torch.testing.assert_close(model.beta[0,0],intercept,atol=0,rtol=0)
    torch.testing.assert_close(model.pi_logits,prior,atol=0,rtol=0)
