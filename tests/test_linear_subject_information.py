"""Information parity, resource planning and failure recovery for linear LCMM."""
from copy import deepcopy

import pytest
import torch

from fast_lcmm._multlcmm import CommonLatentProcessLCMM
import fast_lcmm._stationarity as stationarity


@pytest.fixture(scope='module', autouse=True)
def _single_thread_information_checks():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def _call(counts, markers=2):
    rows = sum(counts)
    position = torch.arange(rows, dtype=torch.float64)
    time = .1 * position + .2 * torch.sin(position)
    X = torch.stack((torch.ones_like(time), time, time.square()), dim=1)
    Y = torch.stack([.3 * time + .1 * marker + torch.cos(.7 * position + marker)
                     for marker in range(markers)], dim=1)
    return (X, torch.ones(rows, 1, dtype=torch.float64), Y,
            torch.repeat_interleave(torch.arange(len(counts)), torch.tensor(counts)),
            len(counts))


def _tensors(call):
    return dict(zip(('X', 'Z', 'Y', 'subject_idx', 'N'), call))


def _assert_state(model, expected):
    for name, value in model.state_dict().items():
        torch.testing.assert_close(value, expected[name], rtol=0, atol=0)


def _identified_objective(model):
    bases = {name: parameter.detach().clone() for name, parameter in model.named_parameters()}
    pieces, specs, size = [], [], 0
    for name, parameter in model.named_parameters():
        mask = torch.full(parameter.shape, parameter.requires_grad, dtype=torch.bool)
        if name == 'pi_logits': mask[-1] = False
        if name == 'beta': mask[0, 0] = False
        if name == 'chol_D': mask[:] = False
        indices = mask.reshape(-1).nonzero().reshape(-1)
        if not indices.numel(): continue
        pieces.append(parameter.detach().reshape(-1)[indices])
        specs.append((name, indices, size, indices.numel()))
        size += indices.numel()
    values = torch.cat(pieces).requires_grad_(True)
    def objective(current, prepared_call):
        parameters = dict(bases)
        for name, indices, first, count in specs:
            parameters[name] = bases[name].reshape(-1).scatter(
                0, indices, current[first:first+count]).reshape(bases[name].shape)
        return torch.func.functional_call(model, parameters, prepared_call)
    return values, objective


def test_subject_plan_covers_rows_once_without_splitting_subjects():
    counts = [2, 4, 3, 5, 1, 1]
    call = _call(counts)
    size, row_cap = 5, 6
    work_limit = row_cap * call[2].shape[1] * size * size
    chunks, reason = stationarity._linear_subject_batches(call, size, work_limit)
    assert reason == ''
    assert chunks == [(0, 6, 0, 2), (6, 9, 2, 3), (9, 15, 3, 5), (15, 16, 5, 6)]
    coverage = torch.zeros(sum(counts), dtype=torch.long)
    for first, last, subject_first, subject_last in chunks:
        coverage[first:last] += 1
        assert (last-first) * call[2].shape[1] * size * size <= work_limit
        local = call[3][first:last] - subject_first
        torch.testing.assert_close(torch.bincount(local, minlength=subject_last-subject_first),
            torch.tensor(counts[subject_first:subject_last]), rtol=0, atol=0)
    torch.testing.assert_close(coverage, torch.ones_like(coverage), rtol=0, atol=0)


@pytest.mark.parametrize('layout', [
    'missing_subject', 'negative', 'unsorted', 'offset', 'N_exceeds_rows',
    'None_Z', 'None_index', 'short_X', 'short_index', 'float_index', 'empty', 'bool_N'])
def test_subject_plan_rejects_unsupported_layout_without_allocating_information(layout):
    call = list(_call([2, 1, 3]))
    if layout == 'missing_subject':
        call[3], call[4] = torch.tensor([0, 0, 2, 2, 3, 3]), 4
    elif layout == 'negative': call[3] = torch.tensor([-1, 0, 0, 1, 2, 2])
    elif layout == 'unsorted': call[3] = torch.tensor([0, 1, 0, 2, 2, 2])
    elif layout == 'offset': call[3], call[4] = call[3]+1, 4
    elif layout == 'N_exceeds_rows': call[4] = call[2].shape[0]+1
    elif layout == 'None_Z': call[1] = None
    elif layout == 'None_index': call[3] = None
    elif layout == 'short_X': call[0] = call[0][:-1]
    elif layout == 'short_index': call[3] = call[3][:-1]
    elif layout == 'float_index': call[3] = call[3].double()
    elif layout == 'empty': call = [value[:0] for value in call[:-1]] + [0]
    elif layout == 'bool_N': call[4] = True
    chunks, reason = stationarity._linear_subject_batches(tuple(call), 4, 1000)
    assert chunks is None and reason == 'unsupported_subject_layout'


@pytest.mark.parametrize('size,limit', [(0, 1), (-1, 10), (1, 0), (1, -10)])
def test_subject_plan_requires_positive_limits(size, limit):
    with pytest.raises(ValueError, match='Positive coordinate and work limits'):
        stationarity._linear_subject_batches(_call([2]), size, limit)


def test_single_long_subject_is_rejected_without_truncation():
    call = _call([2, 7, 1])
    chunks, reason = stationarity._linear_subject_batches(call, 5, 6*2*5*5)
    assert chunks is None and reason == 'single_subject_exceeds_batch_work_limit'


@pytest.mark.parametrize('classes,trainable', [
    (1, (False, False)), (3, (True, True)), (3, (True, False, True, False))])
def test_subject_information_matches_full_real_likelihood_gradient_and_hessian(classes, trainable):
    markers = len(trainable)
    model = CommonLatentProcessLCMM(classes, 3, 1, markers, link_names=['linear']*markers,
        link_kwargs=[{'trainable': enabled} for enabled in trainable]).double()
    with torch.no_grad():
        model.beta.copy_(torch.arange(classes*3).reshape(classes, 3).double()*.015)
        model.beta[0, 0] = 0.
        model.pi_logits.copy_(torch.arange(classes).double()*.03)
        model.pi_logits[-1] = 0.
        model.log_sigma.copy_(torch.linspace(-.1, .2, markers))
        for marker, link in enumerate(model.link_fns):
            if link.trainable:
                link.intercept.fill_(.1*marker)
                link.log_scale.fill_(.05*marker)
    call = _call([2, 4, 3, 5, 1], markers)
    before = deepcopy(model.state_dict())
    values, objective = _identified_objective(model)
    work_limit = 6 * markers * values.numel()**2
    chunks, reason = stationarity._linear_subject_batches(call, values.numel(), work_limit)
    assert reason == '' and len(chunks) > 1
    full_loss = objective(values, call)
    full_gradient = torch.autograd.grad(full_loss, values)[0]
    full_information = torch.autograd.functional.hessian(lambda point: objective(point, call), values)
    work = []
    information = stationarity._linear_subject_information(objective, values, call, chunks, work.append)
    batch_loss = torch.zeros((), dtype=torch.float64)
    batch_gradient = torch.zeros_like(values)
    for first, last, subject_first, subject_last in chunks:
        batch_call = tuple(tensor[first:last] for tensor in call[:3]) + (
            call[3][first:last]-subject_first, subject_last-subject_first)
        value = objective(values, batch_call)
        batch_loss += value.detach()
        batch_gradient += torch.autograd.grad(value, values)[0]
    torch.testing.assert_close(batch_loss, full_loss.detach(), rtol=1e-11, atol=1e-9)
    torch.testing.assert_close(batch_gradient, full_gradient, rtol=1e-10, atol=1e-9)
    torch.testing.assert_close(information, full_information, rtol=1e-10, atol=1e-9)
    assert sum(work) == call[2].numel()*values.numel()**2 and max(work) <= work_limit
    assert len(work) == len(chunks) and information.grad_fn is None
    _assert_state(model, before)


@pytest.mark.parametrize('failure', ['exception', 'nonfinite'])
def test_late_information_batch_cannot_return_partial_matrix(monkeypatch, failure):
    call = _call([2, 2, 2])
    model = CommonLatentProcessLCMM(1, 3, 1, 2, link_names=['linear']*2,
        link_kwargs=[{'trainable': True}]*2).double()
    before = deepcopy(model.state_dict())
    values, objective = _identified_objective(model)
    chunks, _ = stationarity._linear_subject_batches(call, values.numel(), 2*2*values.numel()**2)
    original = torch.autograd.functional.hessian
    attempts = []
    def interrupted(function, point, *args, **kwargs):
        attempts.append(True)
        if len(attempts) == 2:
            if failure == 'exception': raise RuntimeError('injected late information failure')
            return torch.full((point.numel(), point.numel()), float('nan'), dtype=point.dtype)
        return original(function, point, *args, **kwargs)
    monkeypatch.setattr(torch.autograd.functional, 'hessian', interrupted)
    work = []
    error = RuntimeError if failure == 'exception' else ValueError
    with pytest.raises(error, match='injected late|non-finite batch'):
        stationarity._linear_subject_information(objective, values, call, chunks, work.append)
    assert len(work) == len(attempts) == 2
    _assert_state(model, before)


class _AdditiveQuadratic(CommonLatentProcessLCMM):
    """An identified subject-additive objective isolates search and accounting."""
    def numerical_guard_reasons(self):
        # The fixture's quadratic identifies each coordinate independently;
        # equal beta rows do not duplicate densities in this replaced objective.
        # Preserve all actual scale/prior guards used by the failure tests.
        return [reason for reason in super().numerical_guard_reasons()
                if reason != 'identical_mixture_components']

    def __init__(self):
        super().__init__(5, 3, 1, 4, link_names=['linear']*4,
                         link_kwargs=[{'trainable': True}]*4)
        self.forward_rows = []
        self.double()
        with torch.no_grad():
            for parameter in self.parameters(): parameter.fill_(.1)
            self.beta[0, 0] = 0.
            self.pi_logits[-1] = 0.

    def forward(self, X, Z, Y, subject_idx, N):
        self.forward_rows.append(X.shape[0])
        terms = [self.pi_logits[:-1], self.beta.flatten()[1:], self.log_sigma,
                 *[parameter for link in self.link_fns for parameter in link.parameters()]]
        return X.shape[0] * sum(.5*(parameter*parameter).sum() for parameter in terms)


def _large_quadratic_problem():
    # Its actual 6000 x 4 input and 30 identified coordinates exceed the gate;
    # the quadratic keeps differentiation cheap without faking input geometry.
    model = _AdditiveQuadratic()
    call = _call([2]*3000, 4)
    return model, call


@pytest.mark.parametrize('unsupported', ['long_singleton', 'None_Z', 'unsorted'])
def test_large_unsupported_plan_restores_guarded_original_state(monkeypatch, unsupported):
    model, call = _large_quadratic_problem()
    if unsupported == 'long_singleton': call = _call([6000], 4)
    elif unsupported == 'None_Z': call = (call[0], None, *call[2:])
    else:
        index = call[3].clone()
        index[1], index[2] = index[2].clone(), index[1].clone()
        call = (*call[:3], index, call[4])
    with torch.no_grad(): model.log_sigma[0] = 9.
    before = deepcopy(model.state_dict())
    monkeypatch.setattr(torch.optim.LBFGS, 'step', lambda *args: pytest.fail('Skipped plan optimized'))
    result = stationarity.polish_linear_stationarity(model, _tensors(call), 1e-5)
    assert result['precision_polish'] == 'skipped_curvature_work_limit'
    assert result['precision_curvature_skip_reason'] == (
        'single_subject_exceeds_batch_work_limit' if unsupported == 'long_singleton'
        else 'unsupported_subject_layout')
    _assert_state(model, before)


def test_planning_exception_restores_guarded_original_state(monkeypatch):
    model, call = _large_quadratic_problem()
    with torch.no_grad(): model.log_sigma[0] = 9.
    before = deepcopy(model.state_dict())
    def failed_plan(*args): raise RuntimeError('injected planning allocation failure')
    monkeypatch.setattr(stationarity, '_linear_subject_batches', failed_plan)
    result = stationarity.polish_linear_stationarity(model, _tensors(call), 1e-5)
    assert result['precision_polish'] == 'skipped_curvature_work_limit'
    assert result['precision_curvature_skip_reason'] == 'subject_batch_planning_failed'
    assert 'injected planning allocation failure' in result['precision_polish_error']
    _assert_state(model, before)


def test_large_search_certifies_returned_point_and_accounts_for_all_batches(monkeypatch):
    model, call = _large_quadratic_problem()
    before = deepcopy(model.state_dict())
    monkeypatch.setattr(torch.optim.LBFGS, 'step', lambda self, closure: closure())
    result = stationarity.polish_linear_stationarity(model, _tensors(call), 1e-5)
    diagnostics = result['diagnostics']
    assert result['converged'] and diagnostics['score_satisfied']
    assert diagnostics['precision_information_method'] == 'subject_chunks'
    assert diagnostics['precision_final_min_information_eigenvalue'] > 0
    assert diagnostics['precision_curvature_work_estimate'] > diagnostics['precision_curvature_work_limit']
    assert diagnostics['precision_maximum_batch_curvature_work_estimate'] <= diagnostics['precision_curvature_work_limit']
    assert diagnostics['precision_information_batch_count'] == 2
    assert diagnostics['precision_batch_hessian_evaluations'] == (
        diagnostics['precision_hessian_evaluations']*diagnostics['precision_information_batch_count'])
    assert diagnostics['precision_cumulative_curvature_work_estimate'] == (
        diagnostics['precision_curvature_work_estimate']*diagnostics['precision_hessian_evaluations'])
    assert diagnostics['precision_cumulative_full_curvature_work_estimate'] == diagnostics['precision_cumulative_curvature_work_estimate']
    # Four direct model calls (initial/final likelihood and full score) surround
    # the functional objective calls counted by the optimizer.
    assert diagnostics['precision_objective_evaluations'] == len(model.forward_rows)-4
    for name in ('chol_D',):
        torch.testing.assert_close(model.state_dict()[name], before[name], rtol=0, atol=0)
    assert model.beta[0, 0] == before['beta'][0, 0]
    assert model.pi_logits[-1] == before['pi_logits'][-1]


def test_failed_final_batch_cannot_reuse_earlier_positive_information(monkeypatch):
    model, call = _large_quadratic_problem()
    monkeypatch.setattr(torch.optim.LBFGS, 'step', lambda self, closure: closure())
    original = torch.autograd.functional.hessian
    attempts = []
    def fail_last_final_batch(function, point, *args, **kwargs):
        attempts.append(point.detach().clone())
        if len(attempts) == 6: raise RuntimeError('injected final batch failure')
        return original(function, point, *args, **kwargs)
    monkeypatch.setattr(torch.autograd.functional, 'hessian', fail_last_final_batch)
    result = stationarity.polish_linear_stationarity(model, _tensors(call), 1e-5)
    diagnostics = result['diagnostics']
    assert len(attempts) == diagnostics['precision_batch_hessian_evaluations'] == 6
    assert diagnostics['score_satisfied'] and not result['converged']
    assert not diagnostics['precision_positive_information']
    assert diagnostics['precision_final_min_information_eigenvalue'] is None
    assert 'injected final batch failure' in diagnostics['precision_polish_error']
    assert diagnostics['precision_cumulative_curvature_work_estimate'] == diagnostics['precision_cumulative_full_curvature_work_estimate']
    assert all(bool(torch.isfinite(value).all()) for value in model.state_dict().values())


def test_small_path_uses_bitwise_identical_full_information_without_chunk_planning(monkeypatch):
    model = CommonLatentProcessLCMM(3, 3, 1, 4, link_names=['linear']*4,
        link_kwargs=[{'trainable': True}]*4).double()
    call = _call([2, 3, 1, 4], 4)
    values, objective = _identified_objective(model)
    expected = torch.autograd.functional.hessian(lambda point: objective(point, call), values)
    expected = (expected+expected.T)/2
    before = deepcopy(model.state_dict())
    original_eigenvalues = torch.linalg.eigvalsh
    observed = []
    def record_information(matrix, *args, **kwargs):
        observed.append(matrix.detach().clone())
        return original_eigenvalues(matrix, *args, **kwargs)
    monkeypatch.setattr(torch.linalg, 'eigvalsh', record_information)
    monkeypatch.setattr(torch.optim.LBFGS, 'step', lambda self, closure: closure())
    monkeypatch.setattr(stationarity, '_linear_curvature_directions', lambda *args: [])
    monkeypatch.setattr(stationarity, '_linear_subject_batches',
        lambda *args: pytest.fail('Small problem entered subject planning'))
    result = stationarity.polish_linear_stationarity(model, _tensors(call), 1e-5)
    assert observed
    torch.testing.assert_close(observed[0], expected, rtol=0, atol=0)
    assert result['diagnostics']['precision_information_method'] == 'full_rows'
    assert result['diagnostics']['precision_information_batch_count'] == 1
    _assert_state(model, before)
