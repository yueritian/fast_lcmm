"""Reference-component starts preserve a physical, symmetric location split."""
from copy import deepcopy

import pytest
import torch

import fast_lcmm._multlcmm as module
from fast_lcmm._starts import apply_posterior_trajectory_split


class UnidentifiedLocationModel(module.CommonLatentProcessLCMM):
    """Independent test comparator allowing the raw symmetric intercepts."""

    def _latent_beta(self):
        return self.beta


DEVICES = [('cpu', torch.float32), ('cpu', torch.float64)]
if torch.cuda.is_available():
    DEVICES += [('cuda', torch.float32), ('cuda', torch.float64)]


def split_problem(names=('linear', 'beta', 'splines'), device='cpu', dtype=torch.float64,
                  parent=0, q=1, raw=False):
    time = torch.linspace(-.6, .8, 12, device=device, dtype=dtype)
    X = torch.stack((torch.ones_like(time), time, time.square()), dim=1)
    Y = torch.stack([.4 + (m + 1) * time + .17 * time.square()
                     for m in range(len(names))], dim=1)
    Z = X[:, :q]
    tensors = dict(X=X, Z=Z, Y=Y, subject_idx=torch.arange(4, device=device).repeat_interleave(3), N=4)
    cls = UnidentifiedLocationModel if raw else module.CommonLatentProcessLCMM
    kwargs = [{'trainable': True} if name == 'linear' else
              {'intnodes': 5, 'node_type': 'equi'} if name == 'splines' else {}
              for name in names]
    model = cls(5, 3, q, len(names), link_names=list(names), link_kwargs=kwargs).to(
        device=device, dtype=dtype)
    model.fit_links(Y.detach().cpu().numpy())
    with torch.no_grad():
        model.beta.copy_(torch.tensor([[0., .3, -.1], [.8, -.2, .1], [-.7, .6, .2],
                                      [0., .3, -.1], [0., .3, -.1]], device=device, dtype=dtype))
        model.beta[3:].copy_(model.beta[parent])
        model.pi_logits.copy_(torch.tensor([-.5, .3, -.1, -.5, -.5], device=device, dtype=dtype))
        model.log_sigma.copy_(torch.linspace(-.2, .2, len(names), device=device, dtype=dtype))
        if q == 2:
            model.chol_D.copy_(torch.tensor([0., .16, -.3], device=device, dtype=dtype))
        for name, link in zip(names, model.link_fns):
            if name == 'linear':
                link.intercept.fill_(.13)
                link.log_scale.fill_(.27)
            elif name == 'beta':
                link.beta1.fill_(.23)
                link.beta2.fill_(-.35)
                link.beta3.fill_(.27)
                link.log_beta4.fill_(-.4)
            elif name == 'splines':
                link.raw_coef.copy_(torch.linspace(.12, .87, link.raw_coef.numel(),
                                                   device=device, dtype=dtype))
    model._component_split_diagnostics = dict(split_parent_component=parent, split_source_classes=3)
    directions = torch.tensor([[.6, -.2, .1], [.3, .4, -.1], [-.2, .1, .3]],
                              device=device, dtype=dtype)
    geometry = [dict(directions=directions.clone(), effective_subjects=3.7) for _ in range(3)]
    return model, tensors, geometry


def assert_state_exact(model, before):
    for name, value in model.state_dict().items():
        torch.testing.assert_close(value, before[name], atol=0, rtol=0, equal_nan=True)


@pytest.mark.parametrize('device,dtype', DEVICES)
def test_reference_split_has_symmetric_center_and_preserves_other_physical_residuals(device, dtype):
    model, tensors, geometry = split_problem(device=device, dtype=dtype)
    before = deepcopy(model.state_dict())
    before_links, before_jac = model._transform_continuous_links(tensors['Y'])
    before_links, before_jac = before_links.detach(), before_jac.detach()
    assert apply_posterior_trajectory_split(model, geometry, 1, tensors)
    after_links, after_jac = model._transform_continuous_links(tensors['Y'])
    tol = 4e-6 if dtype == torch.float32 else 2e-13
    copies = [0, 3, 4]
    original_residual = before_links - (tensors['X'] @ before['beta'][0])[:, None]
    residuals = torch.stack([after_links - (tensors['X'] @ model._latent_beta()[k])[:, None]
                             for k in copies])
    torch.testing.assert_close(residuals.mean(dim=0), original_residual, atol=tol, rtol=tol)
    torch.testing.assert_close(residuals[0] - original_residual,
                               original_residual - residuals[-1], atol=tol, rtol=tol)
    for component in [1, 2]:
        original = before_links - (tensors['X'] @ before['beta'][component])[:, None]
        after = after_links - (tensors['X'] @ model._latent_beta()[component])[:, None]
        torch.testing.assert_close(after, original, atol=tol, rtol=tol)
        torch.testing.assert_close(model.beta[component, 1:], before['beta'][component, 1:],
                                   atol=0, rtol=0)
    torch.testing.assert_close(after_jac, before_jac, atol=0, rtol=0)
    assert float(model.beta[0, 0].detach()) == 0.
    assert model._component_split_diagnostics['split_direction_verified_rows'] == len(tensors['Y'])
    assert model._component_split_diagnostics['split_direction_location_rebase']
    for name in ['pi_logits', 'log_sigma', 'chol_D']:
        torch.testing.assert_close(model.state_dict()[name], before[name], atol=0, rtol=0)


@pytest.mark.parametrize('device,dtype', DEVICES)
@pytest.mark.parametrize('names', [('linear', 'linear'), ('linear', 'beta'),
                                  ('linear', 'splines'), ('linear', 'beta', 'splines'), ('beta',)])
@pytest.mark.parametrize('q', [1, 2])
def test_location_identification_matches_unidentified_original_likelihood_and_posteriors(
        device, dtype, names, q):
    model, tensors, geometry = split_problem(names, device, dtype, q=q)
    raw, _, _ = split_problem(names, device, dtype, q=q, raw=True)
    raw.load_state_dict(model.state_dict())
    direction = .5 * geometry[0]['directions'][:, 0]
    with torch.no_grad():
        for offset, component in zip([-1., 0., 1.], [0, 3, 4]):
            raw.beta[component].add_(offset * direction)
    call = tuple(tensors[key] for key in ('X', 'Z', 'Y', 'subject_idx', 'N'))
    raw_ll = raw.compute_loglik(*call).detach()
    raw_posterior = raw.posterior_probs(*call)
    assert apply_posterior_trajectory_split(model, geometry, 1, tensors)
    tol = 1e-5 if dtype == torch.float32 else 1e-12
    torch.testing.assert_close(model.compute_loglik(*call).detach(), raw_ll, atol=tol, rtol=tol)
    torch.testing.assert_close(model.posterior_probs(*call), raw_posterior, atol=tol, rtol=tol)


@pytest.mark.parametrize('parent', [1, 2])
def test_nonreference_split_retains_original_parameter_changes_without_requiring_tensors(parent):
    model, _, geometry = split_problem(parent=parent)
    before = deepcopy(model.state_dict())
    expected = before['beta'].clone()
    direction = .5 * geometry[parent]['directions'][:, 0]
    for offset, component in zip([-1., 0., 1.], [parent, 3, 4]):
        expected[component].add_(offset * direction)
    assert apply_posterior_trajectory_split(model, geometry, parent + 1)
    torch.testing.assert_close(model.beta, expected, atol=0, rtol=0)
    for name, value in model.state_dict().items():
        if name != 'beta':
            torch.testing.assert_close(value, before[name], atol=0, rtol=0)
    assert not model._component_split_diagnostics['split_direction_location_rebase']


@pytest.mark.parametrize('frozen', [0, 1, 2])
def test_any_frozen_link_location_rejects_reference_split_transactionally(frozen):
    model, tensors, geometry = split_problem()
    location = [model.link_fns[0].intercept, model.link_fns[1].beta3,
                model.link_fns[2].raw_coef][frozen]
    location.requires_grad_(False)
    before = deepcopy(model.state_dict())
    assert not apply_posterior_trajectory_split(model, geometry, 1, tensors)
    assert model._component_split_diagnostics['split_direction_skip_reason'] == 'link_location_fixed'
    assert_state_exact(model, before)


@pytest.mark.parametrize('case,reason', [
    ('identity', 'unsupported_marker_link'), ('thresholds', 'unsupported_marker_link'),
    ('single_linear', 'reference_rebase_inactive_link_path'),
    ('missing_data', 'split_validation_input_missing'),
    ('nonconstant_intercept', 'invalid_split_validation_input'),
    ('nonfinite_observation', 'invalid_split_validation_input'),
    ('nonfinite_initial_parameter', 'nonfinite_initial_state'),
    ('unfitted_range', 'link_range_unfitted'),
    ('unidentified_reference', 'reference_intercept_not_identified'),
])
def test_unsupported_reference_splits_leave_complete_state_unchanged(case, reason):
    model, tensors, geometry = split_problem()
    if case in {'identity', 'thresholds'}:
        model.link_names[-1] = case
    elif case == 'single_linear':
        model, tensors, geometry = split_problem(('linear',))
    elif case == 'missing_data':
        tensors = None
    elif case == 'nonconstant_intercept':
        tensors['X'][3, 0] = .9
    elif case == 'nonfinite_observation':
        tensors['Y'][3, 0] = float('nan')
    elif case == 'nonfinite_initial_parameter':
        with torch.no_grad():
            model.log_sigma[0] = float('nan')
    elif case == 'unfitted_range':
        model.link_fns[1]._range_fitted = False
    elif case == 'unidentified_reference':
        with torch.no_grad():
            model.beta[0, 0] = .2
    before = deepcopy(model.state_dict())
    assert not apply_posterior_trajectory_split(model, geometry, 1, tensors)
    assert model._component_split_diagnostics['split_direction_skip_reason'] == reason
    assert_state_exact(model, before)


@pytest.mark.parametrize('failure,reason', [
    ('raise_after_first_location', 'reference_location_shift_failed'),
    ('omit_last_location', 'reference_link_location_shift_mismatch'),
    ('alter_scale', 'reference_rebase_changed_other_coordinates'),
    ('alter_prior', 'reference_rebase_changed_other_coordinates'),
    ('alter_sigma', 'reference_rebase_changed_other_coordinates'),
    ('alter_covariance', 'reference_rebase_changed_other_coordinates'),
    ('alter_spline_shape', 'reference_rebase_changed_other_coordinates'),
    ('nonfinite_location', 'nonfinite_split_state'),
])
def test_partial_link_shift_or_numeric_failure_restores_all_parameters_and_caches(
        monkeypatch, failure, reason):
    model, tensors, geometry = split_problem()
    model._transform_continuous_links(tensors['Y'])
    spline = model.link_fns[-1]
    cache = (spline._basis_cache_key, spline._basis_cache, spline._basis_cache_input)
    before = deepcopy(model.state_dict())
    shift = module._shift_link_location

    def broken_shift(current, delta):
        if failure == 'raise_after_first_location':
            current.link_fns[0].intercept.add_(delta * current.link_fns[0]._scale())
            raise FloatingPointError('injected partial location failure')
        shift(current, delta)
        if failure == 'omit_last_location':
            current.link_fns[-1].raw_coef[0].add_(delta)
        elif failure == 'alter_scale':
            current.link_fns[0].log_scale.add_(.1)
        elif failure == 'alter_prior':
            current.pi_logits[1].add_(.1)
        elif failure == 'alter_sigma':
            current.log_sigma[1].add_(.1)
        elif failure == 'alter_covariance':
            current.chol_D[0].add_(.1)
        elif failure == 'alter_spline_shape':
            current.link_fns[-1].raw_coef[1].add_(.1)
        elif failure == 'nonfinite_location':
            current.link_fns[-1].raw_coef[0].fill_(float('inf'))

    monkeypatch.setattr(module, '_shift_link_location', broken_shift)
    assert not apply_posterior_trajectory_split(model, geometry, 1, tensors)
    assert model._component_split_diagnostics['split_direction_skip_reason'] == reason
    assert_state_exact(model, before)
    assert spline._basis_cache_key == cache[0]
    assert spline._basis_cache is cache[1]
    assert spline._basis_cache_input is cache[2]


@pytest.mark.parametrize('device,dtype', DEVICES)
@pytest.mark.parametrize('delta', [1e-4, 1e-6])
def test_resolvable_small_location_shift_is_not_rejected_as_roundoff(device, dtype, delta):
    if dtype == torch.float32 and delta == 1e-6:
        pytest.skip('This displacement is not accurately representable for all float32 link outputs')
    model, tensors, geometry = split_problem(device=device, dtype=dtype)
    geometry[0]['directions'][0, 0] = 2 * delta
    assert apply_posterior_trajectory_split(model, geometry, 1, tensors)
    assert model._component_split_diagnostics['split_direction_location_rebase']
    assert float(model.beta[0, 0].detach()) == 0.


@pytest.mark.parametrize('raw_single', [False, True])
def test_zero_intercept_direction_does_not_require_free_link_location_or_validation_data(raw_single):
    names = ('linear',) if raw_single else ('linear', 'linear')
    model, _, geometry = split_problem(names)
    for link in model.link_fns:
        link.intercept.requires_grad_(False)
    geometry[0]['directions'][0, 0] = 0.
    before = deepcopy(model.state_dict())
    assert apply_posterior_trajectory_split(model, geometry, 1)
    assert not model._component_split_diagnostics['split_direction_location_rebase']
    for name, value in model.state_dict().items():
        if name != 'beta': torch.testing.assert_close(value, before[name], atol=0, rtol=0)


def test_failed_retry_clears_all_prior_success_diagnostics():
    model, tensors, geometry = split_problem()
    assert apply_posterior_trajectory_split(model, geometry, 1, tensors)
    before = deepcopy(model.state_dict())
    assert not apply_posterior_trajectory_split(model, geometry, 1000, tensors)
    assert model._component_split_diagnostics['split_direction_skip_reason'] == 'split_bank_exhausted'
    assert set(k for k in model._component_split_diagnostics if k.startswith('split_direction_')) == {'split_direction_skip_reason'}
    assert_state_exact(model, before)


def test_jacobian_change_is_rejected_even_when_forward_shift_is_correct(monkeypatch):
    model, tensors, geometry = split_problem(('linear', 'linear'))
    before = deepcopy(model.state_dict())
    link = model.link_fns[1]
    old_jacobian = link.log_jacobian

    def altered_jacobian(y):
        changed = (link.intercept != before['link_fns.1.intercept']).to(y.dtype)
        return old_jacobian(y) + .01 * changed

    monkeypatch.setattr(link, 'log_jacobian', altered_jacobian)
    assert not apply_posterior_trajectory_split(model, geometry, 1, tensors)
    assert model._component_split_diagnostics['split_direction_skip_reason'] == 'reference_link_jacobian_mismatch'
    assert_state_exact(model, before)


@pytest.mark.parametrize('device,dtype', DEVICES)
def test_unrepresentable_small_link_displacement_is_rejected_instead_of_silently_lost(device, dtype):
    model, tensors, geometry = split_problem(('linear', 'linear'), device, dtype)
    with torch.no_grad():
        model.link_fns[0].intercept.fill_(1e15 if dtype == torch.float64 else 1e8)
        model.link_fns[0].log_scale.zero_()
    geometry[0]['directions'][0, 0] = 1e-4
    before = deepcopy(model.state_dict())
    assert not apply_posterior_trajectory_split(model, geometry, 1, tensors)
    assert model._component_split_diagnostics['split_direction_skip_reason'] == 'reference_link_location_shift_mismatch'
    assert_state_exact(model, before)


@pytest.mark.parametrize('device,dtype', DEVICES)
def test_unrepresentable_common_beta_displacement_is_rejected_transactionally(device, dtype):
    model, tensors, geometry = split_problem(('linear', 'linear'), device, dtype)
    with torch.no_grad():
        model.beta[1, 0] = 1e15 if dtype == torch.float64 else 1e8
    geometry[0]['directions'][0, 0] = 1e-4
    before = deepcopy(model.state_dict())
    assert not apply_posterior_trajectory_split(model, geometry, 1, tensors)
    assert model._component_split_diagnostics['split_direction_skip_reason'] == 'reference_beta_shift_mismatch'
    assert_state_exact(model, before)


def test_block_verification_covers_last_observation_and_restores_failed_start(monkeypatch):
    model, tensors, geometry = split_problem(('linear', 'linear'))
    tensors = dict(tensors, X=tensors['X'].repeat(700, 1), Y=tensors['Y'].repeat(700, 1))
    before = deepcopy(model.state_dict())
    transform = model._transform_continuous_links
    calls = []

    def fail_only_last_block(y):
        calls.append(len(y))
        gy, jacobian = transform(y)
        if len(y) < 8192 and float(model.link_fns[0].intercept.detach()) != float(
                before['link_fns.0.intercept']):
            gy = gy.clone()
            gy[-1, -1] += .1
        return gy, jacobian

    monkeypatch.setattr(model, '_transform_continuous_links', fail_only_last_block)
    assert not apply_posterior_trajectory_split(model, geometry, 1, tensors)
    assert calls == [8192, 8192, 208, 208]
    assert model._component_split_diagnostics['split_direction_skip_reason'] == 'reference_link_shift_mismatch'
    assert_state_exact(model, before)
