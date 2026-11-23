"""Bounded precision polish for continuous shared random-intercept models."""
from copy import deepcopy
import math
import torch


def polish_linear_stationarity(model, tensors, tol):
    """Keep total-likelihood score checks; scale only the optimizer objective.

    Hessians are restricted to at most 64 identified coordinates. Indefinite
    information, hard scale guards, and failed steps cannot certify convergence.
    This is an optimizer step, not a standard-error estimator.
    """
    if (model.beta.dtype != torch.float64 or model.q != 1 or model.M < 2
            or any(name != 'linear' for name in model.link_names)):
        return None
    call=(tensors['X'],tensors['Z'],tensors['Y'],tensors['subject_idx'],tensors['N'])
    from ._fit import _score_diagnostics
    original_state=deepcopy(model.state_dict())
    original_loss=float(model(*call).detach())
    guarded=[model.log_sigma, *[link.log_scale for link in model.link_fns]]
    outside=any(bool((p.detach().abs()>=8).any()) for p in guarded)
    initial_score=_score_diagnostics(model,call)
    if initial_score['score_satisfied'] and not outside:
        return None
    # These bounds are numerical protection in the likelihood, not statistical
    # constraints. Re-enter their interior so gradients can move the scales.
    with torch.no_grad():
        for p in guarded: p.clamp_(-7.9,7.9)
    bases={name:p.detach().clone() for name,p in model.named_parameters()}
    specs,pieces=[],[]
    size=0
    for name,p in model.named_parameters():
        mask=torch.full(p.shape,p.requires_grad,dtype=torch.bool,device=p.device)
        if name=='pi_logits': mask[-1]=False
        if name=='beta': mask[0,0]=False
        if name=='chol_D': mask[:]=False
        indices=mask.reshape(-1).nonzero().reshape(-1)
        if not indices.numel(): continue
        specs.append((name,indices,size,indices.numel()))
        pieces.append(p.detach().reshape(-1)[indices])
        size+=indices.numel()
    if not pieces or size>64:
        model.load_state_dict(original_state)
        return {'precision_polish':'skipped_parameter_limit','precision_free_parameters':size}
    flat=torch.cat(pieces).requires_grad_(True)
    def parameters(values):
        updated=dict(bases)
        for name,indices,start,count in specs:
            updated[name]=bases[name].reshape(-1).scatter(
                0,indices,values[start:start+count]).reshape(bases[name].shape)
        return updated
    def objective(values):
        return torch.func.functional_call(model,parameters(values),call)
    rounding=max(1e-10,64*torch.finfo(torch.float64).eps*abs(original_loss))
    trace=[]
    error=''
    positive_information=False
    best_values=None
    best_loss=original_loss
    best_score=initial_score['max_abs_score']
    def retain(values):
        nonlocal best_values,best_loss,best_score
        value=objective(values)
        gradient=torch.autograd.grad(value,values)[0]
        loss,score=float(value.detach()),float(gradient.detach().abs().max())
        if math.isfinite(loss) and math.isfinite(score) and (loss<best_loss
                or (loss<=best_loss+rounding and score<best_score)):
            best_values=values.detach().clone()
            best_loss,best_score=loss,score
        return value,gradient
    try:
        optimizer=torch.optim.LBFGS([flat],max_iter=100,history_size=30,
            line_search_fn='strong_wolfe',tolerance_change=1e-15,tolerance_grad=1e-11)
        def closure():
            optimizer.zero_grad()
            value=objective(flat)/max(int(tensors['N']),1)
            value.backward()
            return value
        for _ in range(2):
            optimizer.step(closure)
            value,gradient=retain(flat)
            trace.append({'stage':'scaled_lbfgs','loglik':-float(value.detach()),
                          'max_abs_score':float(gradient.detach().abs().max())})
        for _ in range(5):
            value,gradient=retain(flat)
            hessian=torch.autograd.functional.hessian(objective,flat)
            hessian=(hessian+hessian.T)/2
            if not bool(torch.isfinite(hessian).all()):
                error='non-finite observed information'
                break
            eigenvalues=torch.linalg.eigvalsh(hessian)
            positive_information=bool(eigenvalues[0]>max(1e-10,float(eigenvalues[-1])*1e-12))
            trace.append({'stage':'newton','loglik':-float(value.detach()),
                'max_abs_score':float(gradient.detach().abs().max()),
                'min_information_eigenvalue':float(eigenvalues[0]),
                'positive_information':positive_information})
            if not positive_information:
                error='singular or indefinite observed information'
                break
            if float(gradient.detach().abs().max())<=1e-4: break
            step=torch.linalg.solve(hessian,gradient)
            accepted=False
            for rate in (1.,.5,.25,.125):
                candidate=(flat-rate*step).detach().requires_grad_(True)
                candidate_value=objective(candidate)
                candidate_gradient=torch.autograd.grad(candidate_value,candidate)[0]
                if (bool(torch.isfinite(candidate_value)) and candidate_value<=value+rounding
                        and candidate_gradient.abs().max()<gradient.abs().max()):
                    flat=candidate
                    retain(flat)
                    accepted=True
                    break
            if not accepted:
                error='no improving curvature step'
                break
    except (RuntimeError,ValueError) as exc:
        error=str(exc)
    if best_values is None:
        model.load_state_dict(original_state)
    else:
        with torch.no_grad():
            for name,value in parameters(best_values).items():
                dict(model.named_parameters())[name].copy_(value)
    score=_score_diagnostics(model,call)
    guard_active=any(bool((p.detach().abs()>=8).any()) for p in guarded)
    converged=bool(score['score_satisfied'] and positive_information and not guard_active and not error)
    diag=dict(score,likelihood_stable=converged,precision_polish='scaled_lbfgs_newton',
        precision_free_parameters=size,precision_guard_recovery=outside,
        precision_guard_active=guard_active,precision_positive_information=positive_information,
        precision_polish_error=error,precision_polish_trace=trace)
    model._optimization_diagnostics=diag
    return {'loglik':-float(model(*call).detach()),'converged':converged,
            'iterations':len(trace),'diagnostics':diag}
