"""Statistical constraints and failure handling for numerical start/refinement work."""
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch
from fast_lcmm._link import BetaLink
from fast_lcmm._beta_optimizer import _beta_joint_score_polish, polish_beta_stationarity
from fast_lcmm._fit import _score_diagnostics
import fast_lcmm._multlcmm as module
from fast_lcmm._starts import posterior_trajectory_geometry,apply_posterior_trajectory_split


class JointQuadratic(torch.nn.Module):
    def __init__(self, curvature=1e20, penalty=1e7, guarded=False):
        super().__init__()
        self.link_names=['beta']
        self.link_fns=torch.nn.ModuleList([BetaLink().double()])
        self.beta=torch.nn.Parameter(torch.zeros((2,1),dtype=torch.float64))
        self.log_sigma=torch.nn.Parameter(torch.zeros(1,dtype=torch.float64))
        self.pi_logits=torch.nn.Parameter(torch.zeros(2,dtype=torch.float64))
        self.curvature,self.penalty,self.guarded=curvature,penalty,guarded
        self.link_fns[0].fit_range(torch.tensor([0.,1.],dtype=torch.float64))
        with torch.no_grad():self.link_fns[0].beta3.fill_(1.)

    def forward(self,*args):
        u,v=self.beta[1,0],self.log_sigma[0]
        residual=self.link_fns[0].beta3-1.+1e-4*u+2e-4*v
        return .5*self.curvature*residual.square()+.5*self.penalty*((u-1e-8).square()+(v+5e-9).square())

    def numerical_guard_reasons(self):return ['test_guard'] if self.guarded else []


def quadratic_tensors():
    return {'X':torch.ones((2,1),dtype=torch.float64),'Z':torch.ones((2,1),dtype=torch.float64),
        'Y':torch.tensor([[0.],[1.]],dtype=torch.float64),'subject_idx':torch.arange(2),'N':2}


def test_joint_correction_reduces_all_scores_with_fixed_location_and_identification():
    model=JointQuadratic();tensors=quadratic_tensors()
    before=deepcopy(model.state_dict())
    call=tuple(tensors[k] for k in ('X','Z','Y','subject_idx','N'))
    initial=_score_diagnostics(model,call)
    diagnostic=_beta_joint_score_polish(model,tensors,1e-10)
    final=_score_diagnostics(model,call)
    assert final['score_satisfied'] and final['max_abs_score']<initial['max_abs_score']
    assert final['evaluated_loglik']>=initial['evaluated_loglik']-1e-10
    torch.testing.assert_close(model.link_fns[0].beta3,before['link_fns.0.beta3'],atol=0,rtol=0)
    assert float(model.beta[0,0].detach())==0. and float(model.pi_logits[-1].detach())==0.
    for name in ('link_fns.0.beta1','link_fns.0.beta2','link_fns.0.log_beta4'):
        torch.testing.assert_close(model.state_dict()[name],before[name],atol=0,rtol=0)
    assert diagnostic['precision_joint_score_trace']
    assert 'precision_certified' not in diagnostic


@pytest.mark.parametrize('options',[{'curvature':1e2},{'guarded':True},{'penalty':-1e7}])
def test_joint_correction_preserves_state_when_unneeded_guarded_or_likelihood_worsens(options):
    model=JointQuadratic(**options);before=deepcopy(model.state_dict())
    diagnostic=_beta_joint_score_polish(model,quadratic_tensors(),1e-10)
    assert not diagnostic['precision_joint_score_trace']
    for name,value in model.state_dict().items():
        torch.testing.assert_close(value,before[name],atol=0,rtol=0)


def test_joint_correction_numeric_failure_restores_state_and_records_work(monkeypatch):
    model=JointQuadratic();before=deepcopy(model.state_dict());forward=model.forward
    def fail_trial(*args):
        if float(model.beta[1,0].detach())!=0.:raise FloatingPointError('trial failure')
        return forward(*args)
    monkeypatch.setattr(model,'forward',fail_trial)
    diagnostic=_beta_joint_score_polish(model,quadratic_tensors(),1e-10)
    assert diagnostic['precision_joint_score_candidates_attempted']>0
    assert 'trial failure' in diagnostic['precision_joint_score_errors']
    for name,value in model.state_dict().items():
        torch.testing.assert_close(value,before[name],atol=0,rtol=0)


def test_score_search_does_not_certify_a_model_with_unused_shape_information():
    model=JointQuadratic()
    result=polish_beta_stationarity(model,quadratic_tensors(),1e-5)
    assert not result['converged']
    assert not result['diagnostics']['precision_certified']
    assert not result['diagnostics']['precision_positive_information']


def test_fixed_beta_location_has_one_screening_model_evaluation():
    model=JointQuadratic();model.link_fns[0].beta3.requires_grad_(False)
    diagnostic=_beta_joint_score_polish(model,quadratic_tensors(),1e-10)
    assert diagnostic['precision_joint_score_screening_model_evaluations']==1
    assert diagnostic['precision_joint_score_iterations_attempted']==0


@pytest.mark.parametrize('shape,scale',[(.006,1e-12),(2.,.2),(1e-7,1e-9)])
def test_beta_chart_origin_is_exactly_the_actual_parameter_state(shape,scale):
    from test_beta_optimizer import problem
    from fast_lcmm._beta_optimizer import BetaCoordinates
    model,tensors=problem(shape,.98,scale)
    coordinates=BetaCoordinates(model,tensors)
    actual=coordinates.parameters(coordinates.initial)
    for name,p in model.named_parameters():
        torch.testing.assert_close(actual[name],p.detach(),atol=0,rtol=0)
    call=tuple(tensors[k] for k in ('X','Z','Y','subject_idx','N'))
    torch.testing.assert_close(coordinates.objective(coordinates.initial),model(*call),atol=0,rtol=0)


def expansion_data():
    n,t=12,4
    time=np.tile(np.linspace(0,1,t),n)
    subject=np.repeat(np.arange(n),t)
    y=np.repeat(np.linspace(-2,2,n),t)+time*np.repeat(np.linspace(1,-1,n),t)
    return pd.DataFrame({'ID':subject,'Time':time,'Y1':y,'Y2':.6*y+.2*time})


def expanded_model(frame=None,split_rank=0):
    frame=expansion_data() if frame is None else frame
    tensors=module._prepare_multivariate(frame,'Y1 + Y2 ~ Time','ID','~ 1',
        torch.device('cpu'),tensor_dtype=torch.float64,standardize_y=False)
    previous=SimpleNamespace(ng=3,conv=1,loglik=-100.,latent_fixef=np.zeros((3,2)),outcome_intercepts=None,
        stderr=np.ones(2),ranef_var=np.ones((1,1)),proportions=np.array([.2,.3,.5]),
        link_params=[{'link':'linear','intercept':0.,'scale':1.}]*2)
    model=module.CommonLatentProcessLCMM(4,2,1,2,link_names=['linear']*2,
        link_kwargs=[{'trainable':True}]*2).double()
    module._init_from_prev(model,previous,tensors,split_rank=split_rank)
    return model,tensors,previous


def test_split_geometry_uses_observations_and_is_invariant_to_row_order():
    frame=expansion_data()
    model,tensors,_=expanded_model(frame)
    geometry=posterior_trajectory_geometry(model,tensors,3)
    reordered,other,_=expanded_model(frame.iloc[::-1])
    repeated=posterior_trajectory_geometry(reordered,other,3)
    for a,b in zip(geometry,repeated):
        torch.testing.assert_close(a['directions'],b['directions'],atol=1e-10,rtol=1e-10)
    changed=frame.copy();changed['Y1']*=3.;changed['Y2']*=3.
    alternative,other,_=expanded_model(changed)
    different=posterior_trajectory_geometry(alternative,other,3)
    assert not torch.allclose(geometry[0]['directions'],different[0]['directions'])


@pytest.mark.parametrize('rank',[0,1,2])
def test_split_preserves_uncopied_physical_residuals_and_identification(rank):
    model,tensors,_=expanded_model(split_rank=rank)
    geometry=posterior_trajectory_geometry(model,tensors,3)
    before=deepcopy(model.state_dict());parent=model._component_split_diagnostics['split_parent_component']
    before_transformed=model._transform_continuous_links(tensors['Y'])[0].detach().clone()
    before_residuals=before_transformed[:,None,:]-(tensors['X']@model._latent_beta().T)[:,:,None]
    assert apply_posterior_trajectory_split(model,geometry,rank+1,tensors)
    assert float(model.beta[0,0].detach())==0.
    after_transformed=model._transform_continuous_links(tensors['Y'])[0].detach()
    after_residuals=after_transformed[:,None,:]-(tensors['X']@model._latent_beta().T)[:,:,None]
    for k in set(range(model.K))-{parent,3}:
        torch.testing.assert_close(after_residuals[:,k],before_residuals[:,k],atol=1e-10,rtol=1e-10)
    if parent!=0:
        for name,value in model.state_dict().items():
            if name!='beta':torch.testing.assert_close(value,before[name],atol=0,rtol=0)
    assert bool(torch.isfinite(model.beta).all())


def test_split_bank_exhaustion_and_fixed_coefficients_fall_back_without_state_changes():
    model,tensors,_=expanded_model();geometry=posterior_trajectory_geometry(model,tensors,3)
    before=deepcopy(model.state_dict())
    assert not apply_posterior_trajectory_split(model,geometry,3*model.p*3+1)
    model.beta.requires_grad_(False)
    assert not apply_posterior_trajectory_split(model,geometry,1)
    for name,value in model.state_dict().items():
        torch.testing.assert_close(value,before[name],atol=0,rtol=0)


@pytest.mark.parametrize('explicit',[False,True])
@pytest.mark.parametrize('rep',[1,4])
def test_default_split_bank_is_cached_and_explicit_initialization_is_preserved(monkeypatch,explicit,rep):
    _,_,previous=expanded_model();calls=[];starts=[]
    original=module.posterior_trajectory_geometry
    def geometry(*args):calls.append(True);return original(*args)
    def fit(model,tensors,*args,**kwargs):
        starts.append(deepcopy(getattr(model,'_component_split_diagnostics',{})))
        return module._current_ll(model,tensors),False,1,{}
    monkeypatch.setattr(module,'posterior_trajectory_geometry',geometry)
    monkeypatch.setattr(module,'_fit_one',fit)
    monkeypatch.setattr(module,'_lbfgs_loop',lambda m,t,*a:(module._current_ll(m,t),False,0,''))
    monkeypatch.setattr('fast_lcmm._stationarity.polish_stationarity',lambda *a:None)
    module.multlcmm(expansion_data(),'Y1 + Y2 ~ Time','ID',ng=4,B=previous,
        rep=rep,maxiter=1,device='cpu',dtype='float64',verbose=False,
        start_strategies='residual_quantile' if explicit else None)
    assert len(starts)==rep
    assert len(calls)==(1 if not explicit and rep>1 else 0)
    if explicit or rep==1: assert all('split_direction_method' not in row for row in starts)
    else:
        assert 'split_direction_method' not in starts[0]
        assert all('split_direction_method' in row for row in starts[1:])


def test_geometry_resource_limit_is_checked_before_model_evaluation(monkeypatch):
    model,tensors,_=expanded_model();tensors=dict(tensors,N=10_000_000)
    def forbidden(*args):raise AssertionError('Resource-limited initializer must not evaluate data')
    monkeypatch.setattr(model,'posterior_probs',forbidden)
    assert posterior_trajectory_geometry(model,tensors,3) is None
    assert model._trajectory_geometry_diagnostics['skip_reason']=='geometry_resource_budget'
