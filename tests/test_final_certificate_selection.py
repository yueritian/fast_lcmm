"""A current certificate may recover a historical search error; scores still veto."""
import importlib
import pytest
import torch
from test_multlcmm_finalists import balanced_data


@pytest.mark.parametrize('precision_converged', [False, True])
@pytest.mark.parametrize('actual_score_passes', [False, True])
def test_current_precision_certificate_and_actual_score_control_finalist_selection(
        monkeypatch, precision_converged, actual_score_passes):
    module = importlib.import_module('fast_lcmm._multlcmm')

    def quadratic(model, *args):
        return sum(.5*parameter.square().sum() for parameter in model.parameters() if parameter.requires_grad)

    def unfinished(model, tensors, *args, **kwargs):
        with torch.no_grad():
            for parameter in model.parameters():parameter.zero_()
        return module._current_ll(model, tensors), False, 1, {}

    def precision(model, tensors, *args):
        if not actual_score_passes:
            with torch.no_grad():model.beta[0, 1] = .5
        return dict(loglik=module._current_ll(model, tensors),converged=precision_converged,iterations=1,
            diagnostics=dict(precision_certified=precision_converged))

    monkeypatch.setattr(module.CommonLatentProcessLCMM,'forward',quadratic)
    monkeypatch.setattr(module,'_fit_one',unfinished)
    monkeypatch.setattr(module,'_lbfgs_loop',lambda m,t,*args:(module._current_ll(m,t),False,1,'earlier trial failed'))
    monkeypatch.setattr('fast_lcmm._stationarity.polish_stationarity',precision)
    result=module.multlcmm(balanced_data(),'Y1 + Y2 ~ Time','ID',ng=1,rep=1,maxiter=1,
        device='cpu',dtype='float64',verbose=False)
    assert (result.conv==1) == (precision_converged and actual_score_passes)
    rows=[r for r in result.rep_diagnostics if r['start_strategy']=='polish_finalist']
    assert rows and all(r['preceding_optimizer_error']=='earlier trial failed' for r in rows)
    assert all(r['precision_recovered_optimizer_error']==precision_converged for r in rows)
    if not actual_score_passes:
        assert not any(r['verified_converged'] for r in rows)
