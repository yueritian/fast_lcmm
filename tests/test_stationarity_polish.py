import numpy as np
import pandas as pd
import torch

from fast_lcmm._multlcmm import CommonLatentProcessLCMM
from fast_lcmm._stationarity import polish_linear_stationarity, polish_stationarity
from fast_lcmm._fit import _score_diagnostics
from fast_lcmm._lcmm import FastLCMMLink


def test_guarded_scale_recovery_reaches_identified_stationary_likelihood():
    # Two correlated markers identify a shared unit-variance random intercept.
    # The starting second marker is stuck outside both exponential guards.
    rng=np.random.default_rng(417)
    n,t=80,5
    time=np.tile(np.linspace(0,1,t),n)
    latent=np.repeat(rng.normal(size=n),t)+.4*time
    y=np.column_stack([.5+1.2*latent+rng.normal(scale=.6,size=n*t),
                       -.2+.8*latent+rng.normal(scale=.5,size=n*t)])
    model=CommonLatentProcessLCMM(1,2,1,2,link_names=['linear','linear'],
        link_kwargs=[{'trainable':True},{'trainable':True}]).double()
    with torch.no_grad():
        model.log_sigma[1]=9.
        model.link_fns[1].log_scale.fill_(-9.)
    tensors={'X':torch.tensor(np.column_stack([np.ones(n*t),time])),
        'Z':torch.ones(n*t,1,dtype=torch.float64),'Y':torch.tensor(y),
        'subject_idx':torch.repeat_interleave(torch.arange(n),t),'N':n}
    call=tuple(tensors[key] for key in ('X','Z','Y','subject_idx','N'))
    initial=float(model(*call).detach())
    result=polish_linear_stationarity(model,tensors,1e-5)
    assert result['converged']
    assert result['loglik']>-initial
    assert _score_diagnostics(model,call)['max_abs_score']<=1e-4
    assert result['diagnostics']['precision_positive_information']
    assert result['diagnostics']['precision_guard_recovery']
    assert not result['diagnostics']['precision_guard_active']


def test_curvature_polish_is_bounded_and_preserves_large_model_state():
    model=CommonLatentProcessLCMM(20,3,1,2,link_names=['linear','linear'],
        link_kwargs=[{'trainable':True},{'trainable':True}]).double()
    with torch.no_grad(): model.log_sigma[0]=9.
    before={name:value.clone() for name,value in model.state_dict().items()}
    tensors={'X':torch.tensor([[1.,0.,0.],[1.,1.,1.]],dtype=torch.float64),
        'Z':torch.ones(2,1,dtype=torch.float64),
        'Y':torch.tensor([[1.,2.],[2.,3.]],dtype=torch.float64),
        'subject_idx':torch.tensor([0,0]),'N':1}
    result=polish_linear_stationarity(model,tensors,1e-5)
    assert result['precision_polish']=='skipped_parameter_limit'
    for name,value in model.state_dict().items(): torch.testing.assert_close(value,before[name])


def test_linear_negative_curvature_search_reaches_actual_positive_information(monkeypatch):
    # Isolate curvature search from LBFGS on a smooth saddle objective. All
    # identified coordinates still participate; no class-specific production
    # rule or saved benchmark answer is involved.
    class SaddleModel(CommonLatentProcessLCMM):
        def forward(self, *args):
            x = self.beta[1, 0]
            terms = [self.pi_logits[:-1], self.beta[0, 1:], self.beta[1, 1:],
                     self.log_sigma, *[p for link in self.link_fns for p in link.parameters()]]
            return (x*x-1)**2 + sum(.5*(p*p).sum() for p in terms)

    model = SaddleModel(2, 2, 1, 2, link_names=['linear', 'linear'],
        link_kwargs=[{'trainable': True}, {'trainable': True}]).double()
    with torch.no_grad():
        for parameter in model.parameters(): parameter.zero_()
        model.beta[1, 0] = .01
    fixed_before = (model.beta[0, 0].clone(), model.pi_logits[-1].clone(), model.chol_D.clone())
    monkeypatch.setattr(torch.optim.LBFGS, 'step', lambda self, closure: closure())
    tensors = {'X': torch.ones(2, 2, dtype=torch.float64),
        'Z': torch.ones(2, 1, dtype=torch.float64), 'Y': torch.zeros(2, 2, dtype=torch.float64),
        'subject_idx': torch.tensor([0, 0]), 'N': 1}
    result = polish_linear_stationarity(model, tensors, 1e-5)
    assert result['converged']
    assert abs(abs(float(model.beta[1, 0].detach()))-1) < 1e-5
    assert result['diagnostics']['max_abs_score'] <= 1e-4
    assert result['diagnostics']['precision_final_min_information_eigenvalue'] > 0
    assert any(not row.get('positive_information', True)
        for row in result['diagnostics']['precision_polish_trace'])
    assert 0 < result['diagnostics']['precision_curvature_iterations'] <= 32
    for before, after in zip(fixed_before, (model.beta[0, 0], model.pi_logits[-1], model.chol_D)):
        torch.testing.assert_close(before, after, rtol=0, atol=0)


def test_linear_search_regularization_cannot_certify_singular_information(monkeypatch):
    class SingularModel(CommonLatentProcessLCMM):
        def forward(self, *args):
            # Class prior and one class trajectory remain unidentified.
            terms = [self.beta[0, 1:], self.log_sigma,
                     *[p for link in self.link_fns for p in link.parameters()]]
            return sum(.5*(p*p).sum() for p in terms)

    model = SingularModel(2, 2, 1, 2, link_names=['linear', 'linear'],
        link_kwargs=[{'trainable': True}, {'trainable': True}]).double()
    with torch.no_grad():
        for parameter in model.parameters(): parameter.fill_(.1)
    monkeypatch.setattr(torch.optim.LBFGS, 'step', lambda self, closure: closure())
    tensors = {'X': torch.ones(2, 2, dtype=torch.float64),
        'Z': torch.ones(2, 1, dtype=torch.float64), 'Y': torch.zeros(2, 2, dtype=torch.float64),
        'subject_idx': torch.tensor([0, 0]), 'N': 1}
    result = polish_linear_stationarity(model, tensors, 1e-5)
    assert result['diagnostics']['score_satisfied']
    assert not result['converged']
    assert not result['diagnostics']['precision_positive_information']
    assert abs(result['diagnostics']['precision_final_min_information_eigenvalue']) < 1e-10


def test_linear_curvature_work_limit_restores_guarded_original_state(monkeypatch):
    model = CommonLatentProcessLCMM(5, 3, 1, 4, link_names=['linear']*4,
        link_kwargs=[{'trainable': True}]*4).double()
    with torch.no_grad(): model.log_sigma[0] = 9.
    before = {name: value.clone() for name, value in model.state_dict().items()}
    monkeypatch.setattr(model, 'forward', lambda *args: torch.tensor(1., dtype=torch.float64))
    monkeypatch.setattr('fast_lcmm._fit._score_diagnostics',
        lambda *args: {'score_satisfied': False, 'max_abs_score': 1.})
    tensors = {'X': None, 'Z': None, 'Y': torch.empty(30000, 4), 'subject_idx': None, 'N': 1}
    result = polish_linear_stationarity(model, tensors, 1e-5)
    assert result['precision_polish'] == 'skipped_curvature_work_limit'
    assert result['precision_curvature_work_estimate'] > 20_000_000
    for name, value in model.state_dict().items():
        torch.testing.assert_close(value, before[name], rtol=0, atol=0)


def test_linear_certificate_rechecks_information_at_retained_point(monkeypatch):
    class QuadraticModel(CommonLatentProcessLCMM):
        def numerical_guard_reasons(self):
            # This fixture replaces the mixture density with an identified
            # quadratic. Equal coefficient rows are not a symmetry of it.
            return [reason for reason in super().numerical_guard_reasons()
                    if reason != 'identical_mixture_components']

        def forward(self, *args):
            terms = [self.pi_logits[:-1], self.beta.flatten()[1:], self.log_sigma,
                     *[p for link in self.link_fns for p in link.parameters()]]
            return sum(.5*(p*p).sum() for p in terms)

    model = QuadraticModel(2, 2, 1, 2, link_names=['linear', 'linear'],
        link_kwargs=[{'trainable': True}, {'trainable': True}]).double()
    with torch.no_grad():
        for parameter in model.parameters(): parameter.fill_(.1)
    monkeypatch.setattr(torch.optim.LBFGS, 'step', lambda self, closure: closure())
    original_hessian = torch.autograd.functional.hessian
    calls = []
    def information(objective, values):
        calls.append(values.detach().clone())
        if len(calls) == 3:
            return -torch.eye(values.numel(), dtype=values.dtype)
        return original_hessian(objective, values)
    monkeypatch.setattr(torch.autograd.functional, 'hessian', information)
    tensors = {'X': torch.ones(2, 2, dtype=torch.float64),
        'Z': torch.ones(2, 1, dtype=torch.float64), 'Y': torch.zeros(2, 2, dtype=torch.float64),
        'subject_idx': torch.tensor([0, 0]), 'N': 1}
    result = polish_linear_stationarity(model, tensors, 1e-5)
    assert len(calls) == 3
    assert result['diagnostics']['score_satisfied']
    assert not result['converged']
    assert not result['diagnostics']['precision_positive_information']
    assert result['diagnostics']['precision_final_min_information_eigenvalue'] == -1.
    torch.testing.assert_close(calls[-1], calls[-2], rtol=0, atol=0)


def test_linear_polish_counts_work_when_second_lbfgs_step_fails(monkeypatch):
    model = CommonLatentProcessLCMM(1, 2, 1, 2, link_names=['linear']*2,
        link_kwargs=[{'trainable': True}]*2).double()
    calls = []
    expected = {}
    def interrupted_step(optimizer, closure):
        parameter = optimizer.param_groups[0]['params'][0]
        calls.append(True)
        optimizer.state[parameter]['n_iter'] = 4 if len(calls)==1 else 6
        if len(calls)==2:
            with torch.no_grad(): parameter.fill_(float('nan'))
            raise RuntimeError('injected second-step failure')
        closure()
        with torch.no_grad(): parameter.sub_(1e-4*parameter.grad)
        value=closure()
        expected.update(values=parameter.detach().clone(),loss=float(value.detach()),
                        score=float(parameter.grad.abs().max()))
        return value
    monkeypatch.setattr(torch.optim.LBFGS, 'step', interrupted_step)
    tensors = {'X': torch.tensor([[1.,0.],[1.,1.]], dtype=torch.float64),
        'Z': torch.ones(2,1,dtype=torch.float64),
        'Y': torch.tensor([[1.,2.],[2.,3.]],dtype=torch.float64),
        'subject_idx': torch.tensor([0,0]), 'N': 1}
    initial_loss = float(model(*[tensors[k] for k in ('X','Z','Y','subject_idx','N')]).detach())
    result = polish_linear_stationarity(model,tensors,1e-5)
    assert result['iterations']==6
    assert result['diagnostics']['precision_lbfgs_iterations']==6
    assert 'injected second-step failure' in result['diagnostics']['precision_search_error']
    assert not result['converged']
    assert result['loglik'] > -initial_loss
    np.testing.assert_allclose(result['loglik'],-expected['loss'],rtol=0,atol=1e-12)
    np.testing.assert_allclose(result['diagnostics']['max_abs_score'],expected['score'],rtol=0,atol=1e-12)
    returned=[]
    for name,p in model.named_parameters():
        mask=torch.full(p.shape,p.requires_grad,dtype=torch.bool)
        if name=='pi_logits':mask[-1]=False
        if name=='beta':mask[0,0]=False
        if name=='chol_D':mask[:]=False
        if mask.any():returned.append(p.detach()[mask])
    torch.testing.assert_close(torch.cat(returned),expected['values'],rtol=0,atol=0)


def _balanced_single_problem(classes=1):
    # Analytic ML: mean=10+2*t, residual variance=3, random variance=1.5.
    offsets = [-2, -2, -1, -1, 1, 1, 2, 2]
    rows = [(i, t, 10 + 2*t + offset + residual)
            for i, offset in enumerate(offsets)
            for t, residual in zip([-1, 0, 1], [1, -2, 1])]
    data = pd.DataFrame(rows, columns=['ID', 'Time', 'Y'])
    tensors = {
        'X': torch.tensor(np.column_stack([np.ones(len(data)), data.Time]), dtype=torch.float64),
        'Z': torch.ones(len(data), 1, dtype=torch.float64),
        'y': torch.tensor(data.Y.to_numpy(), dtype=torch.float64),
        'time_obs': torch.tensor(data.Time.to_numpy(), dtype=torch.float64),
        'subject_idx': torch.tensor(data.ID.to_numpy(), dtype=torch.long),
        'N': len(offsets), 'W': None,
    }
    model = FastLCMMLink(classes, 2, nwg=False, link='linear', trainable=True).double()
    with torch.no_grad():
        model.beta[:, 1] = 2 / np.sqrt(3) + .02
        model.chol_D.fill_(.5 * np.log(.5) + .015)
        model.link_fn.intercept.fill_(10.02)
        model.link_fn.log_scale.fill_(.5 * np.log(3) + .01)
    covariance = 1.5 * np.ones((3, 3)) + 3 * np.eye(3)
    logdet = np.linalg.slogdet(covariance)[1]
    inverse = np.linalg.inv(covariance)
    expected = 0.
    for _, subject in data.groupby('ID'):
        residual = subject.Y.to_numpy() - (10 + 2 * subject.Time.to_numpy())
        expected -= .5 * (3 * np.log(2 * np.pi) + logdet + residual @ inverse @ residual)
    return model, tensors, data, expected


def test_single_link_curvature_matches_analytic_gaussian_likelihood():
    model, tensors, _, expected = _balanced_single_problem()
    result = polish_stationarity(model, tensors, 1e-5)
    assert result['converged']
    np.testing.assert_allclose(result['loglik'], expected, atol=1e-8, rtol=0)
    assert result['diagnostics']['max_abs_score'] <= 1e-4
    assert result['diagnostics']['precision_positive_information']
    np.testing.assert_allclose(float(model.link_fn.intercept.detach()), 10, atol=1e-4)
    np.testing.assert_allclose(float(model.link_fn._scale().detach())**2, 3, atol=1e-4)
    np.testing.assert_allclose(float(model._d2(0).detach()) * 3, 1.5, atol=1e-4)


def test_unidentified_class_prior_cannot_certify_precision_convergence():
    model, tensors, _, _ = _balanced_single_problem(classes=2)
    before = {name: value.clone() for name, value in model.state_dict().items()}
    result = polish_stationarity(model, tensors, 1e-5)
    assert not result['converged']
    assert not result['diagnostics']['precision_positive_information']
    for name, value in model.state_dict().items():
        torch.testing.assert_close(value, before[name], atol=0, rtol=0)


def test_single_link_parameter_limit_leaves_original_state_unchanged():
    model, tensors, _, _ = _balanced_single_problem(classes=24)
    before = {name: value.clone() for name, value in model.state_dict().items()}
    result = polish_stationarity(model, tensors, 1e-5)
    assert result['precision_polish'] == 'skipped_parameter_limit'
    for name, value in model.state_dict().items():
        torch.testing.assert_close(value, before[name], atol=0, rtol=0)


def test_public_lcmm_refines_selected_under_iterated_result(monkeypatch):
    import importlib
    from fast_lcmm._state import prepare_single
    module = importlib.import_module('fast_lcmm._lcmm')
    template, _, data, expected = _balanced_single_problem()

    def unfinished_start(model, tensors, *args, **kwargs):
        model.load_state_dict(template.state_dict())
        call = (tensors['X'], tensors['Z'], tensors['y'], tensors['time_obs'],
                tensors['subject_idx'], tensors['N'], tensors['W'], None)
        ll = -float(model(*call).detach())
        model._optimization_diagnostics = dict(
            _score_diagnostics(model, call), likelihood_stable=False, error='')
        return ll, False, 1

    monkeypatch.setattr(module, '_fit_one', unfinished_start)
    result = module.lcmm(data, 'Y ~ Time', 'ID', ng=1, random='~ 1',
                         link='linear', rep=1, maxiter=1, device='cpu', verbose=False)
    assert result.conv == 1
    np.testing.assert_allclose(result.loglik, expected, atol=1e-8, rtol=0)
    restored, _, call = prepare_single(result, data, 'ID', 'cpu')
    assert _score_diagnostics(restored, call)['score_satisfied']
    assert result.rep_diagnostics[-1]['start_strategy'] == 'polish_finalist'
    assert result.optimization_notes['precision_polish'] == 'identified_curvature_newton'
