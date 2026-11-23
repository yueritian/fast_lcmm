"""Bounded precision polish for identified continuous random-intercept models."""
from copy import deepcopy
import math
import torch


def _linear_subject_batches(call, size, work_limit):
    """Bound each information graph by complete subjects, never split rows.

    The proxy bounds a batch's work, not total arithmetic or measured bytes.
    Unsupported tensor layouts and over-budget single subjects return a reason.
    """
    if size < 1 or work_limit < 1:
        raise ValueError('Positive coordinate and work limits are required')
    X, Z, Y, subject_idx, N = call
    if (not all(isinstance(value, torch.Tensor) for value in (X, Z, Y, subject_idx))
            or X.ndim != 2 or Z.ndim != 2 or Y.ndim != 2
            or subject_idx.ndim != 1 or subject_idx.dtype != torch.long
            or not isinstance(N, int) or isinstance(N, bool)
            or N < 1 or N > Y.shape[0] or Y.shape[1] < 1
            or X.shape[0] != Y.shape[0] or Z.shape[0] != Y.shape[0]
            or subject_idx.numel() != Y.shape[0]):
        return None, 'unsupported_subject_layout'
    if (int(subject_idx[0]) != 0 or int(subject_idx[-1]) != N - 1
            or bool((subject_idx[1:] < subject_idx[:-1]).any())):
        return None, 'unsupported_subject_layout'
    counts = torch.bincount(subject_idx, minlength=N).detach().cpu().tolist()
    if len(counts) != N or any(count == 0 for count in counts):
        return None, 'unsupported_subject_layout'
    row_limit = work_limit // (int(Y.shape[1]) * size * size)
    if max(counts) > row_limit:
        return None, 'single_subject_exceeds_batch_work_limit'
    chunks = []
    first_subject, first_row, batch_rows = 0, 0, 0
    for subject, count in enumerate(counts):
        if batch_rows + count > row_limit:
            chunks.append((first_row, first_row + batch_rows, first_subject, subject))
            first_subject, first_row, batch_rows = subject, first_row + batch_rows, 0
        batch_rows += count
    chunks.append((first_row, int(Y.shape[0]), first_subject, N))
    return chunks, ''


def _linear_subject_information(objective, values, call, subject_batches, record_batch):
    """Sum original information over whole subjects, releasing each graph.

    ``objective(values, prepared_call)`` uses the unchanged model likelihood.
    Record each attempted batch before differentiation so a failed batch remains
    visible in the resource accounting. No partial sum can be returned on error.
    """
    size = values.numel()
    information = torch.zeros((size, size), dtype=values.dtype, device=values.device)
    X, Z, Y, subject_idx, _ = call
    for first, last, subject_first, subject_last in subject_batches:
        batch_call = (X[first:last], Z[first:last], Y[first:last],
                      subject_idx[first:last]-subject_first, subject_last-subject_first)
        record_batch(int(Y[first:last].numel()) * size * size)
        batch_information = torch.autograd.functional.hessian(
            lambda current: objective(current, batch_call), values)
        if not bool(torch.isfinite(batch_information).all()):
            raise ValueError('non-finite batch observed information')
        information.add_(batch_information.detach())
        del batch_information, batch_call
    return information


def _linear_curvature_directions(hessian, gradient, positive_information):
    """Search directions only: regularization never certifies information.

    The regularized and negative-curvature proposals have radius one in a
    diagonal metric. A genuinely positive information matrix also permits
    its undamped Newton direction, subject to the caller's line search.
    """
    scale = hessian.diag().abs().clamp_min(1.).rsqrt()
    scaled = scale[:, None] * hessian * scale[None, :]
    eigenvalues, eigenvectors = torch.linalg.eigh(scaled)
    floor = max(1e-10, float(eigenvalues[-1]) * 1e-8)
    step = -scale * (eigenvectors @ (
        (eigenvectors.T @ (gradient * scale)) / eigenvalues.clamp_min(floor)))
    step = step / max(1., float((step / scale).norm()))
    proposals = [('regularized_newton', step)]
    if positive_information:
        proposals.insert(0, ('identified_newton', -torch.linalg.solve(hessian, gradient)))
    if float(eigenvalues[0]) < -floor:
        proposals.extend((f'negative_curvature_{sign}', sign * scale * eigenvectors[:, 0])
                         for sign in (-1, 1))
    return proposals


def polish_linear_stationarity(model, tensors, tol):
    """Keep total-likelihood score checks; scale only the optimizer objective.

    Hessians use at most 64 identified coordinates. Oversized data uses complete
    subject batches to bound each information graph; total work remains visible.
    Indefinite curvature can guide bounded search,
    but only original information at the returned point certifies convergence.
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
    curvature_work = int(tensors['Y'].numel()) * size * size
    curvature_work_limit = 20_000_000
    subject_batches = None
    if curvature_work > curvature_work_limit:
        planning_error = ''
        try:
            subject_batches, skip_reason = _linear_subject_batches(call, size, curvature_work_limit)
        except (RuntimeError, ValueError) as exc:
            subject_batches, skip_reason = None, 'subject_batch_planning_failed'
            planning_error = str(exc)
        if subject_batches is None:
            model.load_state_dict(original_state)
            return {'precision_polish':'skipped_curvature_work_limit',
                    'precision_free_parameters':size,
                    'precision_curvature_work_estimate':curvature_work,
                    'precision_curvature_work_limit':curvature_work_limit,
                    'precision_curvature_skip_reason':skip_reason,
                    'precision_polish_error':planning_error}
    maximum_batch_work = (curvature_work if subject_batches is None else
        max((last-first)*int(tensors['Y'].shape[1])*size*size
            for first,last,_,_ in subject_batches))
    flat=torch.cat(pieces).requires_grad_(True)
    def parameters(values):
        updated=dict(bases)
        for name,indices,start,count in specs:
            updated[name]=bases[name].reshape(-1).scatter(
                0,indices,values[start:start+count]).reshape(bases[name].shape)
        return updated
    objective_evaluations = 0
    def objective(values, objective_call=call):
        nonlocal objective_evaluations
        objective_evaluations += 1
        return torch.func.functional_call(model,parameters(values),objective_call)
    hessian_evaluations = 0
    batch_hessian_evaluations = 0
    cumulative_curvature_work = 0
    def observed_information(values):
        nonlocal hessian_evaluations, batch_hessian_evaluations, cumulative_curvature_work
        hessian_evaluations += 1
        if subject_batches is None:
            batch_hessian_evaluations += 1
            cumulative_curvature_work += curvature_work
            return torch.autograd.functional.hessian(objective, values)
        def record_batch(work):
            nonlocal batch_hessian_evaluations, cumulative_curvature_work
            batch_hessian_evaluations += 1
            cumulative_curvature_work += work
        return _linear_subject_information(objective, values, call, subject_batches, record_batch)
    def apply(values):
        with torch.no_grad():
            for name,value in parameters(values).items():
                dict(model.named_parameters())[name].copy_(value)
    def guard_reasons(values):
        apply(values)
        return [reason for child in model.modules()
                if hasattr(child,'numerical_guard_reasons')
                for reason in child.numerical_guard_reasons()]
    rounding=max(1e-10,64*torch.finfo(torch.float64).eps*abs(original_loss))
    trace=[]
    error=''
    positive_information=False
    best_values=None
    best_loss=original_loss
    best_score=initial_score['max_abs_score']
    curvature_iterations = 0
    lbfgs_iterations = 0
    optimizer = None
    lbfgs_parameter = flat
    def retain(values):
        nonlocal best_values,best_loss,best_score
        value=objective(values)
        gradient=torch.autograd.grad(value,values)[0]
        loss,score=float(value.detach()),float(gradient.detach().abs().max())
        if (math.isfinite(loss) and math.isfinite(score) and not guard_reasons(values)
                and loss<=original_loss+rounding and (loss<best_loss-rounding
                or (loss<=best_loss+rounding and score<best_score))):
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
        lbfgs_iterations = int(optimizer.state[flat].get('n_iter',0))
        # Normal positive-curvature endpoints stop quickly. Saddles receive a
        # bounded escape search without freezing or deleting any component.
        for _ in range(32):
            value,gradient=retain(flat)
            hessian=observed_information(flat)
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
            if positive_information and float(gradient.detach().abs().max())<=1e-4: break
            best_trial=None
            for method,direction in _linear_curvature_directions(hessian,gradient,positive_information):
                for rate in (1.,.5,.25,.125):
                    candidate=(flat+rate*direction).detach().requires_grad_(True)
                    if guard_reasons(candidate): continue
                    candidate_value=objective(candidate)
                    candidate_gradient=torch.autograd.grad(candidate_value,candidate)[0]
                    loss=float(candidate_value.detach())
                    candidate_score=float(candidate_gradient.detach().abs().max())
                    current_loss=float(value.detach())
                    if (math.isfinite(loss) and math.isfinite(candidate_score)
                            and loss<=original_loss+rounding and (loss<current_loss-rounding
                            or (loss<=current_loss+rounding
                                and candidate_score<float(gradient.detach().abs().max())))):
                        if (best_trial is None or loss<best_trial[0]-rounding
                                or (loss<=best_trial[0]+rounding and candidate_score<best_trial[1])):
                            best_trial=(loss,candidate_score,candidate,method,rate)
            apply(flat)
            if best_trial is None:
                error='no improving curvature step'
                break
            flat=best_trial[2]
            retain(flat)
            curvature_iterations += 1
            trace[-1]['accepted_method']=best_trial[3]
            trace[-1]['accepted_rate']=best_trial[4]
            trace[-1]['accepted_loglik']=-best_trial[0]
        else:
            error='curvature iteration limit reached'
    except (RuntimeError,ValueError) as exc:
        error=str(exc)
    finally:
        if optimizer is not None:
            lbfgs_iterations = int(optimizer.state.get(lbfgs_parameter,{}).get('n_iter',0))
    if best_values is None:
        model.load_state_dict(original_state)
    else:
        apply(best_values)
    score=_score_diagnostics(model,call)
    guard_active=any(bool((p.detach().abs()>=8).any()) for p in guarded)
    # Recompute original, unregularized information at exactly the retained
    # point. A positive matrix at an earlier trial is not a certificate.
    positive_information=False
    final_min_information=None
    if best_values is not None:
        try:
            hessian=observed_information(best_values)
            hessian=(hessian+hessian.T)/2
            if bool(torch.isfinite(hessian).all()):
                eigenvalues=torch.linalg.eigvalsh(hessian)
                final_min_information=float(eigenvalues[0])
                positive_information=bool(eigenvalues[0]>max(1e-10,float(eigenvalues[-1])*1e-12))
        except (RuntimeError,ValueError) as exc:
            error=str(exc)
    converged=bool(score['score_satisfied'] and positive_information and not guard_active)
    search_error = error
    if converged: error=''
    elif not positive_information and not error: error='singular or indefinite observed information'
    diag=dict(score,likelihood_stable=converged,precision_polish='scaled_lbfgs_newton',
        precision_free_parameters=size,precision_guard_recovery=outside,
        precision_guard_active=guard_active,precision_positive_information=positive_information,
        precision_final_min_information_eigenvalue=final_min_information,
        precision_curvature_work_estimate=curvature_work,precision_curvature_work_limit=curvature_work_limit,
        precision_information_method='full_rows' if subject_batches is None else 'subject_chunks',
        precision_information_batch_count=1 if subject_batches is None else len(subject_batches),
        precision_maximum_batch_curvature_work_estimate=maximum_batch_work,
        precision_hessian_evaluations=hessian_evaluations,
        precision_batch_hessian_evaluations=batch_hessian_evaluations,
        precision_cumulative_curvature_work_estimate=cumulative_curvature_work,
        precision_cumulative_full_curvature_work_estimate=curvature_work*hessian_evaluations,
        precision_curvature_iterations=curvature_iterations,precision_curvature_iteration_limit=32,
        precision_lbfgs_iterations=lbfgs_iterations,precision_objective_evaluations=objective_evaluations,
        precision_search_error=search_error,precision_polish_error=error,precision_polish_trace=trace)
    model._optimization_diagnostics=diag
    return {'loglik':-float(model(*call).detach()),'converged':converged,
            'iterations':lbfgs_iterations+curvature_iterations,'diagnostics':diag}


def polish_stationarity(model, tensors, tol):
    """Refine one selected candidate without changing its likelihood target.

    The existing multivariate all-linear path is retained. The additional
    curvature path covers double-precision single-marker continuous links
    and multivariate continuous links with a random intercept. It never
    certifies ordinal models, random slopes, or unidentified information.
    """
    if model.beta.dtype != torch.float64 or model.q != 1:
        return None
    multivariate = hasattr(model, 'link_names')
    if multivariate:
        if model.M < 2:
            return None
        if all(name == 'linear' for name in model.link_names):
            return polish_linear_stationarity(model, tensors, tol)
        if not set(model.link_names).issubset({'linear', 'beta', 'splines'}):
            return None
        call = (tensors['X'], tensors['Z'], tensors['Y'],
                tensors['subject_idx'], tensors['N'])
    else:
        if getattr(model, 'link_name', None) not in {'linear', 'beta', 'splines'}:
            return None
        call = (tensors['X'], tensors['Z'], tensors['y'], tensors['time_obs'],
                tensors['subject_idx'], tensors['N'], tensors['W'],
                tensors.get('cor_time_obs'))

    from ._fit import _score_diagnostics
    if any(getattr(child, 'beta1', None) is not None for child in model.modules()):
        from ._beta_optimizer import polish_beta_stationarity
        return polish_beta_stationarity(model, tensors, tol)
    original_state = deepcopy(model.state_dict())
    bases = {name: p.detach().clone() for name, p in model.named_parameters()}
    specs, pieces, size = [], [], 0
    for name, param in model.named_parameters():
        mask = torch.full(param.shape, param.requires_grad,
                          dtype=torch.bool, device=param.device)
        if name == 'pi_logits':
            mask[-1] = False
        if name == 'beta':
            mask[0, 0] = False
        if name == 'chol_D' and multivariate:
            mask[:] = False
        indices = mask.reshape(-1).nonzero().reshape(-1)
        if not indices.numel():
            continue
        specs.append((name, indices, size, indices.numel()))
        pieces.append(param.detach().reshape(-1)[indices])
        size += indices.numel()
    if not pieces or size > 64:
        return {'precision_polish': 'skipped_parameter_limit',
                'precision_free_parameters': size}

    flat = torch.cat(pieces).requires_grad_(True)

    def parameters(values):
        updated = dict(bases)
        for name, indices, start, count in specs:
            updated[name] = bases[name].reshape(-1).scatter(
                0, indices, values[start:start + count]).reshape(bases[name].shape)
        return updated

    def objective(values):
        return torch.func.functional_call(model, parameters(values), call)

    def apply(values):
        with torch.no_grad():
            for name, value in parameters(values).items():
                dict(model.named_parameters())[name].copy_(value)

    trace, error = [], ''
    converged = False
    positive_information = False
    initial_loss = None
    try:
        initial_loss = float(objective(flat).detach())
        if not math.isfinite(initial_loss):
            raise ValueError('non-finite initial precision likelihood')
        rounding = max(1e-10, 64 * torch.finfo(torch.float64).eps * abs(initial_loss))
        for _ in range(5):
            value = objective(flat)
            gradient = torch.autograd.grad(value, flat)[0]
            hessian = torch.autograd.functional.hessian(objective, flat)
            hessian = (hessian + hessian.T) / 2
            if not (bool(torch.isfinite(value))
                    and bool(torch.isfinite(gradient).all())
                    and bool(torch.isfinite(hessian).all())):
                error = 'non-finite precision likelihood, score, or information'
                break
            eigenvalues = torch.linalg.eigvalsh(hessian)
            positive_information = bool(
                eigenvalues[0] > max(1e-10, float(eigenvalues[-1]) * 1e-12))
            apply(flat)
            full_score = _score_diagnostics(model, call)
            score = full_score['max_abs_score']
            row = {'stage': 'newton', 'loglik': -float(value.detach()),
                   'max_abs_score': score,
                   'min_information_eigenvalue': float(eigenvalues[0]),
                   'positive_information': positive_information}
            trace.append(row)
            if not positive_information:
                error = 'singular or indefinite observed information'
                break
            step = torch.linalg.solve(hessian, gradient)
            remaining_gain = max(0., float((0.5 * gradient.dot(step)).detach()))
            row['predicted_remaining_loglik_gain'] = remaining_gain
            if full_score['score_satisfied'] and remaining_gain <= tol:
                converged = True
                break
            accepted = False
            for rate in (1., .5, .25, .125):
                candidate = (flat - rate * step).detach().requires_grad_(True)
                candidate_value = objective(candidate)
                candidate_gradient = torch.autograd.grad(candidate_value, candidate)[0]
                if (bool(torch.isfinite(candidate_value))
                        and bool(torch.isfinite(candidate_gradient).all())
                        and candidate_value <= value + rounding
                        and candidate_gradient.abs().max() < gradient.abs().max()):
                    flat = candidate
                    accepted = True
                    break
            if not accepted:
                error = 'no improving curvature step'
                break
        if not converged and not error:
            error = 'precision iteration limit'
        if converged:
            apply(flat)
    except (RuntimeError, ValueError) as exc:
        error = str(exc)
        converged = False

    # Failure cannot replace the selected search result with a partial step.
    if not converged:
        model.load_state_dict(original_state)
    score = _score_diagnostics(model, call)
    final_loss = float(model(*call).detach())
    stable = bool(initial_loss is not None and math.isfinite(final_loss)
                  and final_loss <= initial_loss + max(
                      1e-10, 64 * torch.finfo(torch.float64).eps * abs(initial_loss)))
    converged = bool(converged and score['score_satisfied']
                     and positive_information and stable and not error)
    if not converged:
        model.load_state_dict(original_state)
        score = _score_diagnostics(model, call)
        final_loss = float(model(*call).detach())
    diag = dict(score, likelihood_stable=converged,
                precision_polish='identified_curvature_newton',
                precision_free_parameters=size,
                precision_positive_information=positive_information,
                precision_polish_error=error,
                precision_polish_trace=trace)
    model._optimization_diagnostics = diag
    return {'loglik': -final_loss, 'converged': converged,
            'iterations': len(trace), 'diagnostics': diag}
