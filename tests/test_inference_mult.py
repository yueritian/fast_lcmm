"""Inference contracts independent of any manuscript data or fitted fixtures."""
import json
import math
import numpy as np
import pytest
import torch

from fast_lcmm._multlcmm import CommonLatentProcessLCMM
from fast_lcmm.inference_mult import (_FreeSpec, _covariance, _information_qualifications,
                                     MultInference, infer)


@pytest.mark.parametrize('classes,markers,links', [
    (1,2,['linear']*2), (3,4,['linear']*4),
    (2,2,['linear','splines']), (4,2,['linear','beta'])])
def test_identified_layout_and_full_report_jacobian(classes,markers,links):
    model=CommonLatentProcessLCMM(classes,3,1,markers,links).double()
    spec=_FreeSpec(model)
    expected=(classes-1)+(classes*3-1)+markers+sum(link.n_params for link in model.link_fns)
    assert len(spec.names)==expected
    assert len(set(spec.names))==expected
    point=spec.point.clone().requires_grad_(True)
    parameters=spec.parameters(point+.02)
    assert parameters['beta'][0,0]==spec.base['beta'][0,0]
    assert parameters['pi_logits'][-1]==spec.base['pi_logits'][-1]
    torch.testing.assert_close(parameters['chol_D'],spec.base['chol_D'])
    jac=torch.autograd.functional.jacobian(spec.reported,point)
    step=1e-5
    numerical=torch.stack([(spec.reported(point+torch.eye(len(point),dtype=torch.float64)[i]*step)-
                            spec.reported(point-torch.eye(len(point),dtype=torch.float64)[i]*step))/(2*step)
                           for i in range(len(point))],dim=1)
    torch.testing.assert_close(jac,numerical,atol=1e-9,rtol=1e-8)


def test_full_covariance_includes_nuisance_parameter_uncertainty():
    h=np.array([[4.,1.],[1.,2.]])
    status,cov,diag=_covariance(h)
    assert status=='ok'
    np.testing.assert_allclose(cov,np.linalg.inv(h),atol=1e-14)
    assert cov[0,0] != pytest.approx(1/h[0,0])
    assert diag['ridge']==diag['damping']==0


@pytest.mark.parametrize('h,status', [
    ([[1.,2.],[2.,1.]],'not_positive_definite'),
    ([[1.,1.],[1.,1.]],'not_positive_definite'),
    ([[1.,1.-1e-12],[1.-1e-12,1.]],'ill_conditioned'),
    ([[float('nan'),0],[0,1]],'nonfinite_information')])
def test_unreliable_information_never_returns_covariance(h,status):
    actual,cov,_=_covariance(np.array(h))
    assert actual==status and cov is None


def test_coordinate_units_do_not_change_covariance_solution():
    h=np.array([[4.,.5],[.5,2.]])
    scale=np.diag([1e-6,1e6])
    status,cov,_=_covariance(scale@h@scale)
    assert status=='ok'
    np.testing.assert_allclose(scale@cov@scale,np.linalg.inv(h),rtol=1e-13,atol=1e-13)


def test_positive_intervals_fixed_and_derived_rows_and_json():
    result=MultInference('ok',names=('scale','spline'),raw_values=np.array([0.,.1]),
        transforms=('exp','square'),estimates=np.array([1.,.01]),
        estimated_covariance=np.diag([.25,1.]),reported_covariance=np.diag([.25,.04]),
        derived_names=('pi',),derived_values=np.array([.3]),derived_covariance=np.array([[.01]]),
        fixed=(('reference',0.),))
    table=result.coef_table()
    assert table.loc[0,'lower']>0 and np.isnan(table.loc[0,'p'])
    assert table.loc[1,'lower']==0
    assert np.isnan(table.loc[2,'SE'])
    assert 0<table.loc[3,'lower']<table.loc[3,'upper']<1
    json.dumps(result.to_json(),allow_nan=False)
    copy=result.vcov();copy[0,0]=100
    assert result.vcov()[0,0]==.25


def test_failed_result_cannot_produce_regularized_se():
    result=MultInference('ill_conditioned')
    assert result.coef_table().empty
    with pytest.raises(ValueError,match='No reliable covariance'):
        result.vcov()


@pytest.mark.parametrize('field', ['work_limit', 'max_parameters', 'timeout_sec'])
@pytest.mark.parametrize('value', [float('nan'), float('inf'), float('-inf'), 0, -1, True])
def test_invalid_resource_arguments_fail_before_model_work(monkeypatch,field,value):
    import fast_lcmm.inference_mult as module
    def forbidden(*args,**kwargs):raise AssertionError('No model work for invalid options')
    monkeypatch.setattr(module,'restore_model',forbidden)
    with pytest.raises(ValueError,match=field):
        infer(None,None,subject='ID',**{field:value})


def test_warning_and_status_survive_standalone_coefficient_csv():
    from io import StringIO
    import pandas as pd
    result=MultInference('ok',diagnostics={'warnings':['weak_information: inspect uncertainty']},
        names=('beta',),raw_values=np.array([1.]),transforms=('identity',),estimates=np.array([1.]),
        estimated_covariance=np.ones((1,1)),reported_covariance=np.ones((1,1)))
    table=pd.read_csv(StringIO(result.coef_table().to_csv(index=False)))
    assert table.loc[0,'inference_status']=='ok'
    assert 'weak_information' in table.loc[0,'inference_warnings']
    assert table.loc[0,'SE']==1


def test_unsupported_and_nonconverged_do_not_restore_or_fit(monkeypatch):
    from types import SimpleNamespace
    import fast_lcmm.inference_mult as module
    def forbidden(*args,**kwargs):raise AssertionError('restore must not be called')
    monkeypatch.setattr(module,'restore_model',forbidden)
    assert infer(SimpleNamespace(_model_kind='hlme'),None,subject='ID').status=='unsupported_model'
    assert infer(SimpleNamespace(_model_kind='multlcmm',conv=2),None,subject='ID').status=='not_converged'


def _analytic_multivariate():
    """An exact Gaussian ML endpoint from orthogonal factors; no optimizer."""
    import pandas as pd
    from scipy.linalg import hadamard
    from fast_lcmm._multlcmm import FastMultLCMMResult,_prepare_multivariate
    factors=hadamard(8).astype(float)
    records=[]
    for i in range(8):
        for j,t in enumerate([-1.,1.]):
            values=[a+b*(2*t+factors[i,1]+sigma*factors[i,2+2*m+j])
                    for m,(a,b,sigma) in enumerate([(10.,2.,1.),(20.,3.,1.5)])]
            records.append([i,t,*values])
    data=pd.DataFrame(records,columns=['ID','Time','Y1','Y2'])
    config=dict(K=1,p=2,q=1,M=2,link_names=['linear','linear'],
                link_kwargs=[{'trainable':True}]*2,gh_nodes=20)
    model=CommonLatentProcessLCMM(**config).double()
    with torch.no_grad():
        model.beta[0,1]=2
        model.log_sigma.copy_(torch.log(torch.tensor([1.,1.5],dtype=torch.float64)))
        for link,a,b in zip(model.link_fns,[10.,20.],[2.,3.]):
            link.intercept.fill_(a);link.log_scale.fill_(math.log(b))
    tensors=_prepare_multivariate(data,'Y1 + Y2 ~ Time','ID','~ 1',torch.device('cpu'),tensor_dtype=torch.float64,standardize_y=False)
    call=tuple(tensors[k] for k in ['X','Z','Y','subject_idx','N'])
    result=FastMultLCMMResult(ng=1,outcomes=['Y1','Y2'],loglik=-float(model(*call).detach()),
        BIC=0,AIC=0,npm=7,conv=1,niter=0,latent_fixef=np.array([[0.,2.]]),
        outcome_intercepts=np.zeros(2),outcome_loadings=np.ones(2),stderr=np.array([1.,1.5]),
        link_params=[],ranef_var=np.ones((1,1)),proportions=np.ones(1),
        pprob=pd.DataFrame({'subject_id':range(8),'class':np.ones(8,dtype=int),'prob_class1':np.ones(8)}),
        assigned_class=np.zeros(8,dtype=int),subject_ids=np.arange(8),avg_postprob=1.,
        n_subjects=8,n_obs=16,fixed_formula='Y1 + Y2 ~ Time',random_formula='~ 1',
        _y_means=np.zeros(2),_y_stds=np.ones(2),_time_scale=1.,_degree=1,
        _model_kind='multlcmm',_model_config=config,
        _model_state={k:v.detach().clone() for k,v in model.state_dict().items()})
    return result,data


def test_full_inference_matches_analytic_gaussian_information(monkeypatch):
    import math,pickle
    import fast_lcmm._multlcmm as fitting
    result,data=_analytic_multivariate()
    before=pickle.dumps(result,protocol=5)
    def forbidden(*args,**kwargs):raise AssertionError('inference must never fit')
    monkeypatch.setattr(fitting,'_fit_one',forbidden)
    answer=infer(result,data,subject='ID')
    assert answer.status=='ok',answer.diagnostics
    assert len(answer.estimated_names)==len(answer.names)==7
    assert any('log_scale' in name for name in answer.estimated_names)
    assert not any('log_scale' in name for name in answer.names)
    assert before==pickle.dumps(result,protocol=5)
    # Independent closed-form Gaussian expected information. At this exact
    # sample mean/covariance endpoint it equals the observed information.
    b=np.tile([2.,3.],2);sigma=np.tile([1.,1.5],2);t=np.repeat([-1.,1.],2)
    covariance=np.outer(b,b)+np.diag((b*sigma)**2);inverse=np.linalg.inv(covariance)
    gradients_mean=[b*t];gradients_cov=[np.zeros((4,4))]
    for m in range(2):
        mask=np.tile(np.arange(2)==m,2).astype(float)
        gradients_mean.append(np.zeros(4));gradients_cov.append(np.diag(2*(b*sigma)**2*mask))
    for m in range(2):
        mask=np.tile(np.arange(2)==m,2).astype(float);selector=np.diag(mask)
        gradients_mean.extend([mask,2*b*t*mask])
        gradients_cov.extend([np.zeros((4,4)),selector@covariance+covariance@selector])
    information=np.array([[8*(da@inverse@db+.5*np.trace(inverse@va@inverse@vb))
        for db,vb in zip(gradients_mean,gradients_cov)]
        for da,va in zip(gradients_mean,gradients_cov)])
    np.testing.assert_allclose(answer.information,information,atol=1e-9,rtol=1e-9)
    np.testing.assert_allclose(answer.vcov('estimated'),np.linalg.inv(information),atol=1e-10,rtol=1e-9)


def test_complete_unit_chunks_equal_full_information():
    result,data=_analytic_multivariate()
    full=infer(result,data,subject='ID');chunks=infer(result,data,subject='ID',chunk_units=3)
    assert full.status==chunks.status=='ok'
    assert chunks.diagnostics['completed_batches']==3
    np.testing.assert_allclose(chunks.information,full.information,atol=1e-10,rtol=1e-10)
    np.testing.assert_allclose(chunks.vcov(),full.vcov(),atol=1e-10,rtol=1e-10)


def test_changed_input_and_resource_cancellation_are_not_inference_success():
    result,data=_analytic_multivariate()
    assert infer(result,data.iloc[:-1],subject='ID').status=='objective_mismatch'
    assert infer(result,data,subject='ID',timeout_sec=1e-12).status=='resource_aborted'
    assert infer(result,data,subject='ID',work_limit=1).status=='resource_aborted'


def test_actual_model_guard_and_identical_classes_are_rejected():
    result,data=_analytic_multivariate()
    result._model_state['link_fns.0.log_scale'].fill_(8.)
    assert infer(result,data,subject='ID').status=='numeric_guard_boundary'
    result,data=_analytic_multivariate()
    result.ng=2;result.npm=10;result._model_config['K']=2
    model=CommonLatentProcessLCMM(**result._model_config).double()
    result._model_state={k:v.detach().clone() for k,v in model.state_dict().items()}
    answer=infer(result,data,subject='ID')
    assert answer.status=='numeric_guard_boundary'
    assert 'identical_mixture_components' in answer.diagnostics['guards']


def _one_parameter_output(mode, value, variance, *, status='ok', name='marker1|link|parameter'):
    estimate = math.exp(value) if mode == 'exp' else value*value if mode == 'square' else value
    derivative = estimate if mode == 'exp' else 2*value if mode == 'square' else 1.
    return MultInference(status, names=(name,), raw_values=np.array([value]), transforms=(mode,),
                         estimates=np.array([estimate]), estimated_covariance=np.array([[variance]]),
                         reported_covariance=np.array([[derivative**2*variance]]))


def test_weak_information_requires_explicit_covariance_access_and_survives_exports():
    from io import StringIO
    import pandas as pd
    result=_one_parameter_output('exp', -17., 256.**2, status='ok_weak_information')
    result.diagnostics={'warnings':['weak_information: inspect uncertainty']}
    with pytest.raises(ValueError,match='allow_weak=True'):
        result.vcov()
    assert result.vcov(allow_weak=True)[0,0] == result.reported_covariance[0,0]
    table=pd.read_csv(StringIO(result.coef_table().to_csv(index=False)))
    assert table.loc[0,'inference_status']=='ok_weak_information'
    assert table.loc[0,'interval']=='uninformative'
    assert table.loc[0,'parameter_warnings']=='large_log_coordinate_uncertainty'
    assert table.loc[0,'SE']>0 and 'weak_information' in table.loc[0,'inference_warnings']
    document=result.to_json()
    assert document['status']=='ok_weak_information'
    assert document['coefficients'][0]['upper'] == table.loc[0,'upper']
    json.dumps(document,allow_nan=False)


def test_overflowing_weak_log_interval_remains_json_safe():
    result=_one_parameter_output('exp',-17.,512.**2,status='ok_weak_information')
    document=result.to_json()
    assert document['coefficients'][0]['upper'] is None
    assert document['coefficients'][0]['interval']=='uninformative'
    json.dumps(document,allow_nan=False)


def test_allow_weak_never_bypasses_failed_information():
    with pytest.raises(ValueError,match='No reliable covariance'):
        MultInference('ill_conditioned').vcov(allow_weak=True)


def test_numerically_solvable_weak_information_is_separately_qualified():
    status,covariance,certificate=_covariance(np.array([[1.,1.-1e-9],[1.-1e-9,1.]]))
    assert status=='ok'  # the solve succeeds; inference has a separate qualification
    result=_information_qualifications(certificate,['identity']*2,covariance,['a','b'])
    assert any('weak_information:' in x for x in result['warnings'])


@pytest.mark.parametrize('variance,expected', [(1.,False),(1.01,True)])
def test_log_uncertainty_is_flagged_without_a_marker_unit_cutoff(variance,expected):
    certificate={'normalized_condition_number':10.}
    qualification=_information_qualifications(certificate,['exp'],np.array([[variance]]),['scale'])
    assert bool(qualification['weak_log_parameters']) is expected
    # Squared roots have marker-dependent units, unlike log coordinates.
    roots=_information_qualifications(certificate,['square'],np.array([[variance*1e12]]),['spline'])
    assert not roots['warnings']


@pytest.mark.parametrize('root', [1e-8,-1e-8])
def test_near_zero_spline_keeps_reported_scale_and_flags_the_row(root):
    result=_one_parameter_output('square',root,.2**2)
    row=result.coef_table().iloc[0]
    assert row['estimate']==root**2
    assert row['SE']==pytest.approx(2*abs(root)*.2)
    assert row['lower']==0
    assert row['parameter_warnings']=='near_zero_spline_increment'
    assert row['SE_method']=='delta_reported_scale'
    assert row['interval']=='transformed_normal_includes_zero'
    assert np.isnan(row['p'])
    # Unit changes scale root and SE together, retaining the same warning.
    scaled=_one_parameter_output('square',root*1e6,(.2*1e6)**2).coef_table().iloc[0]
    assert scaled['parameter_warnings']==row['parameter_warnings']
    assert scaled['SE']==pytest.approx(row['SE']*1e12)


def test_spline_row_warning_uses_requested_confidence_level():
    result=_one_parameter_output('square',.21,.1**2)
    assert result.coef_table(alpha=.05).iloc[0]['parameter_warnings']==''
    assert result.coef_table(alpha=.01).iloc[0]['parameter_warnings']=='near_zero_spline_increment'


@pytest.mark.parametrize('name,testable', [('latent|class1|slope',True),
    ('membership|class1_vs_class2|logit',True),('marker1|linear|intercept',False),
    ('marker1|beta|beta1',False)])
def test_zero_null_tests_only_default_to_regression_coefficients(name,testable):
    row=_one_parameter_output('identity',2.,.25,name=name).coef_table().iloc[0]
    assert bool(np.isfinite(row['p'])) is testable
    assert row['SE']==.5


def test_newton_diagnostic_is_reported_without_changing_the_endpoint():
    result,data=_analytic_multivariate()
    answer=infer(result,data,subject='ID')
    assert answer.status=='ok'
    assert 0 <= answer.diagnostics['newton_decrement_squared'] < 1e-20
