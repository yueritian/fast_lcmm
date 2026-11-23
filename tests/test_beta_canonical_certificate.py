"""Canonical information is an acceptance criterion, independent of search chart."""
import hashlib

import pytest
import torch

from fast_lcmm._beta_optimizer import _beta_original_information


class Quadratic(torch.nn.Module):
    def __init__(self, matrix):
        super().__init__()
        self.x = torch.nn.Parameter(torch.zeros(2, dtype=torch.float64))
        self.register_buffer('matrix', torch.tensor(matrix, dtype=torch.float64))

    def forward(self):
        return .5 * self.x @ self.matrix @ self.x


def test_diagonal_normalization_cutoff_is_not_invariant_to_shear():
    # Same positive quadratic form, represented in two invertibly related
    # coordinate systems. Sylvester inertia agrees; a quantitative normalized
    # eigenvalue cutoff need not. Only canonical coordinates define acceptance.
    matrix = torch.tensor([[1., 1.-5e-11], [1.-5e-11, 1.]], dtype=torch.float64)
    chart = torch.linalg.inv(torch.linalg.cholesky(matrix).T)
    model = Quadratic(matrix.tolist())
    canonical = _beta_original_information(model, ())
    transformed = _beta_original_information(Quadratic((chart.T@matrix@chart).tolist()), ())
    assert not canonical['positive_information']
    assert canonical['scaled_min_information_eigenvalue'] > 0.
    assert canonical['information_threshold'] == 1e-10
    assert transformed['positive_information']
    assert canonical['curvature_damping'] == 0.


@pytest.mark.parametrize('matrix,positive', [([[4., 1.], [1., 2.]], True),
    ([[1., 1.], [1., 1.]], False), ([[1., 2.], [2., 1.]], False)])
def test_certificate_uses_undamped_information_and_exact_current_state(matrix, positive):
    model = Quadratic(matrix)
    before = {name: value.clone() for name, value in model.state_dict().items()}
    first = _beta_original_information(model, ())
    assert first['positive_information'] == positive
    assert first['canonical_parameter_sha256'] == hashlib.sha256(model.x.detach().numpy().tobytes()).hexdigest()
    for name, value in model.state_dict().items():
        torch.testing.assert_close(value, before[name], atol=0, rtol=0)
    with torch.no_grad():
        model.x[0] = 1.
    second = _beta_original_information(model, ())
    assert second['canonical_parameter_sha256'] != first['canonical_parameter_sha256']
    assert second['positive_information'] == positive


def test_certificate_excludes_only_fixed_identification_coordinates():
    class Identified(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.link_names = ['beta']
            self.beta = torch.nn.Parameter(torch.zeros((2, 2), dtype=torch.float64))
            self.pi_logits = torch.nn.Parameter(torch.zeros(2, dtype=torch.float64))
            self.chol_D = torch.nn.Parameter(torch.zeros((1, 1), dtype=torch.float64))
            self.frozen = torch.nn.Parameter(torch.zeros(1, dtype=torch.float64), requires_grad=False)

        def forward(self):
            # Excluded coordinates have deliberately negative information.
            return (.5*self.beta.reshape(-1)[1:].square().sum()+.5*self.pi_logits[0].square()
                    -self.beta[0, 0].square()-self.pi_logits[-1].square()
                    -self.chol_D.square().sum()-self.frozen.square().sum())

    certificate = _beta_original_information(Identified(), ())
    assert certificate['free_parameters'] == 4
    assert certificate['positive_information']


@pytest.mark.parametrize('canonical_pass', [True, False])
def test_stopping_requires_canonical_certificate_on_returned_state(monkeypatch, canonical_pass):
    import fast_lcmm._beta_optimizer as module

    class Stationary(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.link_names = []
            self.beta = torch.nn.Parameter(torch.zeros((1, 2), dtype=torch.float64))

        def forward(self, *args):
            return .5*self.beta[0, 1].square()

    model = Stationary()
    tensors = {'X': torch.ones((1, 2), dtype=torch.float64),
        'Z': torch.ones((1, 1), dtype=torch.float64), 'Y': torch.ones((1, 1), dtype=torch.float64),
        'subject_idx': torch.zeros(1, dtype=torch.long), 'N': 1}
    original = module._beta_original_information
    fingerprints = []

    def certificate(current, call):
        result = original(current, call)
        fingerprints.append(result['canonical_parameter_sha256'])
        result['positive_information'] = canonical_pass
        return result

    monkeypatch.setattr(module, '_beta_original_information', certificate)
    result = module.polish_beta_stationarity(model, tensors, 1e-5)
    assert result['converged'] == canonical_pass
    diagnostic = result['diagnostics']
    assert diagnostic['precision_final_information']['canonical_parameter_sha256'] == original(model, ())['canonical_parameter_sha256']
    assert fingerprints[-1] == diagnostic['precision_final_information']['canonical_parameter_sha256']
    assert diagnostic['precision_lbfgs_rounds_attempted'] <= 2
    assert diagnostic['precision_lbfgs_iterations'] <= 100
    assert sum(row['stage'] == 'centered_beta_newton' for row in diagnostic['precision_polish_trace']) <= 12
    if canonical_pass:
        assert diagnostic['precision_lbfgs_rounds_attempted'] == 0


def test_last_allowed_step_is_certified_after_actual_state_recheck(monkeypatch):
    import fast_lcmm._beta_optimizer as module

    class QuadraticStep(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.link_names = []
            self.beta = torch.nn.Parameter(torch.tensor([[0., .4]], dtype=torch.float64))

        def forward(self, *args):
            return .5*self.beta[0, 1].square()

    direction = module._beta_curvature_direction

    def half_step(hessian, gradient, tol=None):
        step, diagnostic = direction(hessian, gradient, tol)
        return .5*step, diagnostic

    monkeypatch.setattr(module, '_beta_curvature_direction', half_step)
    tensors = {'X': torch.ones((1, 2), dtype=torch.float64),
        'Z': torch.ones((1, 1), dtype=torch.float64), 'Y': torch.ones((1, 1), dtype=torch.float64),
        'subject_idx': torch.zeros(1, dtype=torch.long), 'N': 1}
    model = QuadraticStep()
    result = module.polish_beta_stationarity(model, tensors, 1e-5)
    diagnostic = result['diagnostics']
    assert result['converged'], result
    assert diagnostic['max_abs_score'] == pytest.approx(.4/2**12)
    assert sum(row['stage'] == 'centered_beta_newton' for row in diagnostic['precision_polish_trace']) == 12
    assert diagnostic['precision_lbfgs_rounds_attempted'] == 0
    assert diagnostic['precision_final_information']['canonical_parameter_sha256'] == module._beta_original_information(model, ())['canonical_parameter_sha256']


@pytest.mark.parametrize('magnitude,damped', [(1e-7, True), (1e-5, False)])
def test_weak_direction_damping_keeps_undamped_stopping_gain(magnitude, damped):
    from fast_lcmm._beta_optimizer import _beta_curvature_direction
    hessian=torch.tensor([[1.,1.-1e-8],[1.-1e-8,1.]],dtype=torch.float64)
    gradient=torch.tensor([magnitude,-magnitude],dtype=torch.float64)
    exact=torch.linalg.solve(hessian,gradient)
    step,diagnostic=_beta_curvature_direction(hessian,gradient,1e-5)
    exact_gain=float(.5*gradient@exact)
    assert diagnostic['positive_information']
    assert diagnostic['predicted_remaining_loglik_gain']==pytest.approx(exact_gain,rel=1e-7)
    assert (diagnostic['curvature_damping']>0.)==damped
    if damped:
        assert float(.5*gradient@step)<exact_gain/10
        assert diagnostic['weak_information_remaining_gain']<=1e-5
    else:
        torch.testing.assert_close(step,exact,atol=1e-10,rtol=1e-10)
