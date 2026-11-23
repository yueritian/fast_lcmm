"""Independent incomplete-beta values and derivatives near a small shape."""
import numpy as np
import pytest
from scipy.special import betainc
import torch

from fast_lcmm._link import BetaLink


@pytest.mark.parametrize("alpha,beta", [(.006, .98), (.001, 5.), (5., .01),
                                       (.2, .3), (1., 1.), (2., 5.), (5., 2.)])
def test_beta_cdf_matches_independent_special_function(alpha, beta):
    link = BetaLink().double()
    z = torch.linspace(.2, .8, 21, dtype=torch.float64)
    actual = link._beta_cdf(z, torch.tensor(alpha), torch.tensor(beta)).detach().numpy()
    np.testing.assert_allclose(actual, betainc(float(torch.tensor(alpha)), float(torch.tensor(beta)), z.numpy()),
                               atol=1e-10, rtol=1e-10)


def test_beta_transform_and_gradient_preserve_tiny_complementary_tail():
    link = BetaLink().double()
    alpha, beta, shift, scale = .006, .98, .996, .00011
    with torch.no_grad():
        link.beta1.fill_(np.log(alpha / beta))
        link.beta2.fill_(-np.log(alpha + beta))
        link.beta3.fill_(shift)
        link.log_beta4.fill_(np.log(scale))
        link.y_min.fill_(0)
        link.y_max.fill_(1)
    link._range_fitted = True
    y = torch.tensor([.1, .3, .7, .9], dtype=torch.float64)
    z = (y.numpy() + .5) / 2
    transformed = link(y)
    # Compute the small upper tail independently, avoiding cancellation in the oracle.
    expected = ((1 - shift) - betainc(beta, alpha, 1 - z)) / scale
    np.testing.assert_allclose(transformed.detach(), expected, atol=1e-8, rtol=1e-9)
    transformed.sum().backward()
    observed = link.beta1.grad.item()
    def reference(b1):
        ratio = np.exp(b1)
        b2 = -np.log(alpha + beta)
        b = 1 / (np.exp(b2) * (1 + ratio))
        a = ratio * b
        return (((1 - shift) - betainc(b, a, 1 - z)) / scale).sum()
    point = np.log(alpha / beta)
    step = 1e-5
    expected_gradient = (reference(point + step) - reference(point - step)) / (2 * step)
    np.testing.assert_allclose(observed, expected_gradient, atol=1e-6, rtol=1e-7)


def test_underflowed_beta_scale_cannot_certify_zero_score():
    from fast_lcmm._fit import _score_diagnostics
    class FlatGuard(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.link = BetaLink().double()
            with torch.no_grad():
                self.link.log_beta4.fill_(-800.)
        def forward(self):
            return self.link._scale().square() + 0 * (
                self.link.beta1 + self.link.beta2 + self.link.beta3)
    model = FlatGuard()
    diagnostic = _score_diagnostics(model, ())
    assert diagnostic["raw_score_satisfied"]
    assert diagnostic["numerical_guard_active"]
    assert not diagnostic["score_satisfied"]
    assert model.link._scale().item() == 0.
    assert 'link:beta_scale_not_representable' in diagnostic['numerical_guard_reasons']


@pytest.mark.parametrize("alpha,beta", [(1e-4, 1e-4), (1e-4, 1e4), (1e4, 1e-4),
    (100., 100.), (1e4, 1e4), (1., 1e4), (1e4, 1.), (10., 1000.),
    (1000., 10.), (.01, .01), (.01, 100.), (100., .01),
    (1e-6, .8), (.8, 1e-6), (1e-6, 1e-6), (1e5, 1e5), (1., 1e5)])
def test_beta_cdf_extreme_shapes_and_observation_tails(alpha, beta):
    link = BetaLink().double()
    z = torch.tensor([1e-6, 1e-4, .001, .01, .1, .3, .5, .7, .9, .99, .999,
                      .9999, 1-1e-6], dtype=torch.float64)
    value = link._beta_cdf(z, torch.tensor(alpha, dtype=torch.float64),
                           torch.tensor(beta, dtype=torch.float64))
    np.testing.assert_allclose(value.detach(), betainc(alpha, beta, z.numpy()),
                               atol=2e-10, rtol=1e-10)


@pytest.mark.parametrize("alpha,beta", [(.006, .98), (.01, .01), (.01, 100.),
                                       (100., 100.), (1000., 1000.), (2., 5.),
                                       (1e-6, .8), (.8, 1e-6)])
def test_beta_shape_gradients_against_independent_finite_differences(alpha, beta):
    link = BetaLink().double()
    z = torch.tensor([.1, .3, .5, .7, .9], dtype=torch.float64)
    a = torch.tensor(np.log(alpha), dtype=torch.float64, requires_grad=True)
    b = torch.tensor(np.log(beta), dtype=torch.float64, requires_grad=True)
    value = link._beta_cdf(z, a.exp(), b.exp()).sum()
    ga, gb = torch.autograd.grad(value, (a, b), create_graph=True)
    step = 1e-5
    reference_a = (betainc(alpha*np.exp(step), beta, z.numpy()).sum()
        - betainc(alpha*np.exp(-step), beta, z.numpy()).sum()) / (2*step)
    reference_b = (betainc(alpha, beta*np.exp(step), z.numpy()).sum()
        - betainc(alpha, beta*np.exp(-step), z.numpy()).sum()) / (2*step)
    np.testing.assert_allclose([ga.item(), gb.item()], [reference_a, reference_b],
                               atol=1e-7, rtol=1e-7)
    assert all(torch.isfinite(v) for v in torch.autograd.grad(ga+gb, (a, b)))


def test_beta_log_jacobian_does_not_floor_tiny_densities():
    from scipy.stats import beta as beta_distribution
    link = BetaLink().double()
    with torch.no_grad():
        link.beta1.fill_(0.)
        link.beta2.fill_(-np.log(2000.))
        link.log_beta4.fill_(np.log(.1))
        link.y_min.fill_(0.)
        link.y_max.fill_(1.)
    link._range_fitted = True
    y = torch.tensor([.01, .2, .5, .8, .99], dtype=torch.float64)
    reference = beta_distribution.logpdf((y.numpy()+.5)/2, 1000., 1000.) - np.log(.1) - np.log(2.)
    np.testing.assert_allclose(link.log_jacobian(y).detach(), reference, atol=1e-10, rtol=1e-10)
    assert reference.min() < np.log(1e-12)


def test_small_positive_scale_preserves_value_gradient_and_import():
    from types import SimpleNamespace
    from fast_lcmm._multlcmm import CommonLatentProcessLCMM, _copy_link_params
    model = CommonLatentProcessLCMM(1, 2, 1, 2, link_names=['linear', 'beta'],
        link_kwargs=[{'trainable': True}, {'epsY': .5}]).double()
    scale = 1e-10
    _copy_link_params(model, SimpleNamespace(link_params=[{'link': 'linear'},
        {'link': 'beta', 'beta1': -20., 'beta2': 0., 'beta3': .999, 'beta4': scale}]))
    link = model.link_fns[1]
    assert link._scale().item() == pytest.approx(scale, rel=1e-14)
    assert not link.numerical_guard_reasons()
    assert link._shape()[0].item() < 1e-4
    y = torch.tensor([.1, .5, .9], dtype=torch.float64)
    link.fit_range(np.array([0., 1.]))
    jacobian = link.log_jacobian(y).sum()
    assert torch.autograd.grad(jacobian, link.log_beta4)[0].item() == pytest.approx(-3.)
    specifications = __import__('fast_lcmm._multlcmm', fromlist=[''])._iter_lcmm_gridsearch_like_nonbeta_specs(model)
    from fast_lcmm._multlcmm import _lcmm_gridsearch_like_spec_value, _set_lcmm_gridsearch_like_spec_value
    spec = next(s for s in specifications if s[1].endswith('.beta4'))
    assert _lcmm_gridsearch_like_spec_value(spec) == pytest.approx(scale, rel=1e-14)
    _set_lcmm_gridsearch_like_spec_value(spec, scale/10)
    assert link._scale().item() == pytest.approx(scale/10, rel=1e-14)


def test_wide_observation_range_does_not_clip_beta_argument_or_jacobian():
    link = BetaLink().double()
    link.fit_range(np.array([0., 1e9]))
    y = torch.tensor([0., .1, 1e9], dtype=torch.float64)
    z = link._rescale(y)
    assert z.min() < 1e-6 and z.max() > 1-1e-6
    from scipy.stats import beta as distribution
    np.testing.assert_allclose(link.log_jacobian(y).detach(),
        distribution.logpdf(z.numpy(), .5, .5)-np.log(1e9+1.), atol=1e-10, rtol=1e-10)


def test_boundary_observation_raises_instead_of_clipping():
    link = BetaLink(epsY=0.).double()
    link.fit_range(np.array([0., 1.]))
    with pytest.raises(FloatingPointError, match='strictly inside'):
        link(torch.tensor([0., 1.], dtype=torch.float64))


@pytest.mark.parametrize('alpha,beta', [(1e-8, 1.), (1e-4, 1e4), (1e-6, .8), (.01, 100.)])
def test_actual_smaller_tail_remains_accurate_with_extreme_shape(alpha, beta):
    link = BetaLink().double()
    z = torch.tensor([1e-6, .001, .1, .25, .5, .75, .9], dtype=torch.float64)
    lower, tail = link._beta_tail(z, torch.tensor(alpha, dtype=z.dtype), torch.tensor(beta, dtype=z.dtype))
    expected = np.where(lower.numpy(), betainc(alpha, beta, z.numpy()), betainc(beta, alpha, 1-z.numpy()))
    np.testing.assert_allclose(tail.detach(), expected, atol=1e-15, rtol=1e-11)
    assert bool((tail <= .5+1e-14).all())


def test_small_shape_complement_value_and_log_shape_gradient_at_integer_shape():
    link = BetaLink().double()
    z = torch.tensor([1e-6, .001, .1, .25, .5], dtype=torch.float64)
    log_a = torch.tensor(np.log(1e-8), dtype=z.dtype, requires_grad=True)
    log_b = torch.tensor(0., dtype=z.dtype, requires_grad=True)
    lower, tail = link._beta_tail(z, log_a.exp(), log_b.exp())
    assert not bool(lower.any())
    expected = -np.expm1(float(log_a.exp().detach())*np.log(z.numpy()))
    np.testing.assert_allclose(tail.detach(), expected, atol=1e-22, rtol=1e-13)
    ga, gb = torch.autograd.grad(tail.sum(), (log_a, log_b), create_graph=True)
    a = float(log_a.exp().detach())
    expected_ga = (-a*np.log(z.numpy())*np.exp(a*np.log(z.numpy()))).sum()
    np.testing.assert_allclose(ga.detach(), expected_ga, atol=1e-22, rtol=1e-12)
    step = 1e-5
    expected_gb = (betainc(np.exp(step), a, 1-z.numpy()).sum()
                   -betainc(np.exp(-step), a, 1-z.numpy()).sum())/(2*step)
    np.testing.assert_allclose(gb.detach(), expected_gb, atol=1e-17, rtol=1e-7)
    assert all(bool(torch.isfinite(value)) for value in torch.autograd.grad(ga+gb, (log_a, log_b)))


def test_small_scale_link_preserves_small_shape_tail_without_cdf_subtraction():
    link = BetaLink().double(); link.fit_range(np.array([0., 1.]))
    with torch.no_grad():
        link.beta1.fill_(np.log(1e-8)); link.beta2.fill_(-np.log1p(1e-8))
        link.beta3.fill_(.99999997); link.log_beta4.fill_(np.log(1e-10))
    y = torch.linspace(0., 1., 17, dtype=torch.float64)
    a, b = [float(value.detach()) for value in link._shape()]
    expected = ((1-float(link.beta3.detach()))-betainc(b, a, 1-link._rescale(y).numpy()))/float(link._scale().detach())
    np.testing.assert_allclose(link(y).detach(), expected, atol=2e-12, rtol=1e-13)


@pytest.mark.parametrize('alpha,beta', [(1e-8, 2e-8), (2e-8, 1e-8), (.1, .1)])
def test_smaller_tail_does_not_require_unrepresentable_complement_argument(alpha, beta):
    link = BetaLink().double()
    z = torch.tensor([1e-100, 1e-10, .001, .1], dtype=torch.float64)
    value = link._beta_cdf(z, torch.tensor(alpha, dtype=z.dtype), torch.tensor(beta, dtype=z.dtype))
    np.testing.assert_allclose(value.detach(), betainc(alpha, beta, z.numpy()), atol=2e-15, rtol=1e-13)


def test_subnormal_shapes_cannot_turn_nonfinite_digamma_into_valid_wrong_probability():
    link = BetaLink().double()
    a, b = [torch.tensor(value, dtype=torch.float64) for value in (1e-309, 2e-309)]
    assert not bool(torch.isfinite(torch.digamma(b)))
    z = torch.tensor([.01, .1, .5], dtype=torch.float64)
    # At shapes this small the finite limiting mass b/(a+b) differs only
    # far below double precision on these strictly interior arguments.
    value = link._beta_cdf(z, a, b)
    np.testing.assert_allclose(value.detach(), float(b/(a+b)), atol=2e-15, rtol=0)


@pytest.mark.parametrize('alpha,beta', [(1e-8, 1.), (1., 1e-8), (.1, .1), (2., 5.)])
def test_shared_shapes_preserve_batched_values_gradients_and_hessian(alpha, beta):
    link = BetaLink().double()
    z = torch.tensor([.001, .1, .25, .5, .75, .9, .999], dtype=torch.float64)
    point = torch.tensor(np.log([alpha, beta]), dtype=z.dtype, requires_grad=True)

    def evaluated(values, expanded):
        a, b = values.exp().unbind()
        if expanded:
            a, b = a.expand_as(z), b.expand_as(z)
        _, tail = link._beta_tail(z, a, b)
        return tail

    shared, batched = evaluated(point, False), evaluated(point, True)
    torch.testing.assert_close(shared, batched, atol=2e-15, rtol=2e-13)
    weights = torch.arange(1, z.numel()+1, dtype=z.dtype)
    shared_gradient = torch.autograd.grad((shared*weights).sum(), point)[0]
    batched_gradient = torch.autograd.grad((batched*weights).sum(), point)[0]
    torch.testing.assert_close(shared_gradient, batched_gradient, atol=2e-14, rtol=2e-12)
    shared_hessian = torch.autograd.functional.hessian(lambda p: (evaluated(p, False)*weights).sum(), point)
    batched_hessian = torch.autograd.functional.hessian(lambda p: (evaluated(p, True)*weights).sum(), point)
    torch.testing.assert_close(shared_hessian, batched_hessian, atol=2e-13, rtol=2e-11)


@pytest.mark.parametrize('z_shape,parameter_shape', [((), (1,)), ((5,), (1, 1)), ((2, 3), ())])
def test_shared_shapes_preserve_broadcast_layout(z_shape, parameter_shape):
    link = BetaLink().double()
    z = torch.full(z_shape, .25, dtype=torch.float64)
    a = torch.full(parameter_shape, .01, dtype=z.dtype, requires_grad=True)
    b = torch.full(parameter_shape, 1., dtype=z.dtype, requires_grad=True)
    lower, tail = link._beta_tail(z, a, b)
    expected_shape = torch.broadcast_shapes(z.shape, a.shape, b.shape)
    assert lower.shape == tail.shape == expected_shape
    np.testing.assert_allclose(tail.detach(), betainc(1., .01, .75), atol=1e-15, rtol=1e-12)
    assert all(bool(torch.isfinite(value).all()) for value in torch.autograd.grad(tail.sum(), (a, b)))
