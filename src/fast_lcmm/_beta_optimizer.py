"""Bounded, equivalent optimizer coordinates for beta-linked models."""
from copy import deepcopy
import hashlib
import math
import torch

from ._link import BetaLink


class BetaCoordinates:
    """Use the link at a training median as location; store canonical state.

    beta3 = I(reference; shapes) - beta4 * location is invertible in real
    arithmetic for positive beta4. Stored floating-point beta3 still has a
    finite resolution near extreme scales. No labels, reference fits, or model
    penalties enter this transform. Fixed identification coordinates remain fixed.
    """

    def __init__(self, model, tensors, max_parameters=64):
        self.model = model
        multivariate = hasattr(model, 'link_names')
        self.call = ((tensors['X'], tensors['Z'], tensors['Y'], tensors['subject_idx'], tensors['N'])
                     if multivariate else
                     (tensors['X'], tensors['Z'], tensors['y'], tensors['time_obs'],
                      tensors['subject_idx'], tensors['N'], tensors['W'], tensors.get('cor_time_obs')))
        self.bases = {name: p.detach().clone() for name, p in model.named_parameters()}
        self.links = []
        for name, module in model.named_modules():
            if not isinstance(module, BetaLink): continue
            marker = int(name.split('.')[-1]) if multivariate else None
            observed = tensors['Y'][:, marker] if multivariate else tensors['y']
            reference = observed.detach().median().reshape(1)
            prefix = name+'.'
            self.links.append((prefix, module, module._rescale(reference).detach()))
            self.bases[prefix+'beta3'] = module(reference).detach().reshape_as(module.beta3)
        self.specs, pieces, self.names, size = [], [], [], 0
        for name, param in model.named_parameters():
            mask = torch.full(param.shape, param.requires_grad, dtype=torch.bool, device=param.device)
            if name == 'pi_logits': mask[-1] = False
            if name == 'beta': mask[0, 0] = False
            if name == 'chol_D' and multivariate: mask[:] = False
            indices = mask.reshape(-1).nonzero().reshape(-1)
            if not indices.numel(): continue
            self.specs.append((name, indices, size, indices.numel()))
            pieces.append(self.bases[name].reshape(-1)[indices])
            self.names.extend(f'{name}[{int(i)}]' for i in indices)
            size += indices.numel()
        self.size = size
        self.initial = torch.cat(pieces) if pieces else torch.empty(0, device=model.beta.device)
        self.allowed = bool(pieces and size <= max_parameters)
        # Centre the computational chart on the exact stored state. A median
        # location round trip may otherwise move canonical beta3 by one ULP.
        # These detached offsets are coordinate constants, not model parameters.
        self.canonical_offsets = {}
        initial_parameters = self.parameters(self.initial)
        self.canonical_offsets = {prefix+'beta3': module.beta3.detach().clone()-initial_parameters[prefix+'beta3'].detach()
            for prefix,module,_ in self.links if module.beta3.requires_grad}

    def parameters(self, values):
        updated = dict(self.bases)
        for name, indices, start, count in self.specs:
            updated[name] = self.bases[name].reshape(-1).scatter(
                0, indices, values[start:start+count]).reshape(self.bases[name].shape)
        for prefix, module, reference in self.links:
            if not module.beta3.requires_grad:
                updated[prefix+'beta3'] = module.beta3.detach()
                continue
            b1, b2 = updated[prefix+'beta1'], updated[prefix+'beta2']
            a = (torch.nn.functional.logsigmoid(b1)-b2).exp()
            b = (torch.nn.functional.logsigmoid(-b1)-b2).exp()
            lower, tail = module._beta_tail(reference, a, b)
            centered = updated[prefix+'log_beta4'].exp()*updated[prefix+'beta3']
            canonical = torch.where(lower, tail-centered, 1-(tail+centered))
            updated[prefix+'beta3'] = canonical.reshape_as(module.beta3)+self.canonical_offsets.get(prefix+'beta3',0.)
        return updated

    def objective(self, values):
        return torch.func.functional_call(self.model, self.parameters(values), self.call)

    def apply(self, values):
        with torch.no_grad():
            for name, value in self.parameters(values).items():
                dict(self.model.named_parameters())[name].copy_(value)


def _beta_curvature_direction(hessian, gradient, tol=None):
    """Use damping to search weak curvature, never to certify information.

    The unmodified information determines certification. A positive shift
    only supplies a descent direction when the current information is weak
    or indefinite; backtracking must still accept the original likelihood.
    """
    scale = hessian.diag().abs().clamp_min(1e-12).rsqrt().detach()
    normalized = scale[:, None]*hessian*scale[None, :]
    eigenvalues = torch.linalg.eigvalsh(normalized)
    threshold = max(1e-10, float(eigenvalues[-1])*1e-12)
    positive_information = bool(eigenvalues[0] > threshold)
    damping = 0.
    metric_floor = max(1e-8, float(eigenvalues.abs().max())*1e-6)
    gain_diagnostics = {}
    if not positive_information:
        damping = max(0., metric_floor-float(eigenvalues[0]))
    elif tol is not None:
        exact_step = torch.linalg.solve(normalized, gradient*scale)
        gain_diagnostics['predicted_remaining_loglik_gain'] = max(
            0., float(((gradient*scale)*exact_step).sum().detach())*.5)
        values, vectors = torch.linalg.eigh(normalized)
        projected = vectors.T@(gradient*scale)
        weak = values < metric_floor
        weak_gain = float((.5*projected[weak].square()/values[weak]).sum().detach())
        gain_diagnostics['weak_information_remaining_gain'] = weak_gain
        # Suppress motion towards a weak-information limit only when its
        # remaining gain is already inside the existing likelihood tolerance.
        # Certification still uses the undamped full Newton decrement above.
        if weak_gain <= tol:
            damping = max(0., metric_floor-float(eigenvalues[0]))
    metric = normalized + damping*torch.eye(
        normalized.shape[0], dtype=normalized.dtype, device=normalized.device)
    normalized_step = torch.linalg.solve(metric, gradient*scale)
    return normalized_step*scale, {
        'scaled_min_information_eigenvalue': float(eigenvalues[0]),
        'scaled_max_information_eigenvalue': float(eigenvalues[-1]),
        'information_threshold': threshold,
        'positive_information': positive_information,
        'curvature_damping': damping,
        'direction_method': 'newton' if damping == 0. else 'damped_newton',
        **gain_diagnostics,
    }


def _beta_original_information(model, call):
    """Certify the current stored parameters, not the optimizer chart.

    Diagonal normalization fixes parameter units but its numerical eigenvalue
    cutoff is not invariant under a general change of coordinates. Evaluate
    the original likelihood in the same identified canonical parameters used
    by saved-model consumers; centering and damping are search tools only.
    """
    bases = {name: p.detach().clone() for name, p in model.named_parameters()}
    specs, pieces, size = [], [], 0
    for name, parameter in model.named_parameters():
        mask = torch.full(parameter.shape, parameter.requires_grad,
                          dtype=torch.bool, device=parameter.device)
        if name == 'beta': mask[0, 0] = False
        if name == 'pi_logits': mask[-1] = False
        if name == 'chol_D' and hasattr(model, 'link_names'): mask[:] = False
        indices = mask.reshape(-1).nonzero().reshape(-1)
        if not indices.numel(): continue
        specs.append((name, indices, size, indices.numel()))
        pieces.append(bases[name].reshape(-1)[indices])
        size += indices.numel()
    if not pieces:
        return {'positive_information': False, 'information_coordinates': 'canonical',
                'information_error': 'no identified free parameters'}
    point = torch.cat(pieces).requires_grad_(True)
    def objective(values):
        parameters = dict(bases)
        for name, indices, offset, count in specs:
            parameters[name] = bases[name].reshape(-1).scatter(
                0, indices, values[offset:offset+count]).reshape(bases[name].shape)
        return torch.func.functional_call(model, parameters, call)
    information = torch.autograd.functional.hessian(objective, point)
    information = (information+information.T)/2
    fingerprint = hashlib.sha256(point.detach().cpu().numpy().tobytes()).hexdigest()
    if not bool(torch.isfinite(information).all()):
        return {'positive_information': False, 'information_coordinates': 'canonical',
                'canonical_parameter_sha256': fingerprint, 'information_error': 'nonfinite original information'}
    diagonal = information.diag().abs()
    scale = torch.where(diagonal > 0, diagonal, torch.ones_like(diagonal)).rsqrt()
    eigenvalues = torch.linalg.eigvalsh(scale[:, None]*information*scale[None, :])
    threshold = max(1e-10, float(eigenvalues[-1])*1e-12)
    return {'positive_information': bool(eigenvalues[0] > threshold),
            'scaled_min_information_eigenvalue': float(eigenvalues[0]),
            'scaled_max_information_eigenvalue': float(eigenvalues[-1]),
            'information_threshold': threshold, 'information_coordinates': 'canonical',
            'canonical_parameter_sha256': fingerprint, 'free_parameters': size,
            'curvature_damping': 0.0}


def _beta_location_resolution(model, call, score_tol):
    """Diagnose conditional location resolution, without changing acceptance.

    The one-coordinate curvature holds all nuisance parameters fixed. This
    does not prove that joint parameter adjustment cannot reach stationarity
    or that a finite maximum does not exist.
    """
    links = [(name, module) for name, module in model.named_modules()
             if isinstance(module, BetaLink) and module.beta3.requires_grad]
    if not links:
        return []
    loss = model(*call)
    gradients = torch.autograd.grad(loss, [link.beta3 for _, link in links],
                                    create_graph=True, allow_unused=True)
    details = []
    for (name, link), gradient in zip(links, gradients):
        if gradient is None or not gradient.requires_grad:
            continue
        curvature = torch.autograd.grad(gradient.sum(), link.beta3,
                                        retain_graph=True, allow_unused=True)[0]
        if curvature is None:
            continue
        location = link.beta3.detach()
        up = (torch.nextafter(location, torch.full_like(location, math.inf))-location).abs()
        down = (location-torch.nextafter(location, torch.full_like(location, -math.inf))).abs()
        ulp = torch.maximum(up, down)
        estimated_step = float((curvature.detach().abs()*ulp).max())
        details.append({'link': name, 'beta3_score': float(gradient.detach().abs().max()),
            'beta3_curvature': float(curvature.detach().abs().max()),
            'beta3_ulp': float(ulp.max()), 'beta_scale': float(link._scale().detach()),
            'estimated_conditional_score_step_per_ulp': estimated_step,
            'score_tol': score_tol,
            'conditional_resolution_limited': math.isfinite(estimated_step) and estimated_step > score_tol})
    return details


def _prefer_beta_precision_candidate(loss, score, best_loss, best_score, rounding):
    """Break likelihood ties inside arithmetic resolution by canonical score."""
    return (math.isfinite(loss) and math.isfinite(score) and
            (loss < best_loss-rounding or
             (loss <= best_loss+rounding and score < best_score)))


def _beta_rounding_score_polish(model, call, rounding, score_tol=1e-4):
    """Reduce a resolution-limited location score using representable nuisances.

    A tiny beta scale can make a Newton location step smaller than one ULP.
    Mixed derivatives propose small changes in other *free* coordinates;
    candidates are accepted only after the original likelihood and full
    canonical score improve within rounding. This is search, not information
    certification, and leaves all identification coordinates unchanged.
    """
    from ._fit import _score_diagnostics
    locations = {id(link.beta3) for link in model.modules()
                 if isinstance(link, BetaLink) and link.beta3.requires_grad}
    parameters = [(name, p) for name, p in model.named_parameters() if p.requires_grad]
    trace, errors = [], []
    attempted_iterations, attempted_candidates, model_evaluations = 0, 0, 1
    baseline = deepcopy(model.state_dict())
    initial = _score_diagnostics(model, call)
    best_loss, best_score = -initial['evaluated_loglik'], initial['max_abs_score']
    original_loss = best_loss
    for iteration in range(4):
        try:
            model_evaluations += 1
            value = model(*call)
            gradients = torch.autograd.grad(value, [p for _, p in parameters],
                                            create_graph=True, allow_unused=True)
            candidates = [(i, g) for i, g in enumerate(gradients) if g is not None]
            if not candidates:
                break
            target_index, target_gradient = max(candidates,
                key=lambda row: float(row[1].detach().abs().max()))
            _, target_parameter = parameters[target_index]
            if id(target_parameter) not in locations or best_score <= score_tol:
                break
            target = target_gradient.sum()
            mixed = torch.autograd.grad(target, [p for _, p in parameters], allow_unused=True)
            curvature = mixed[target_index]
            location = target_parameter.detach()
            ulp = (torch.nextafter(location, torch.full_like(location, math.inf))-location).abs()
            if curvature is None or float((curvature.detach().abs()*ulp).max()) <= score_tol:
                break
            attempted_iterations += 1
            proposals = []
            for (name, parameter), derivative in zip(parameters, mixed):
                if derivative is None or id(parameter) in locations:
                    continue
                for index in range(parameter.numel()):
                    # Respect the same identified coordinates as BetaCoordinates.
                    if ((name == 'beta' and index == 0) or
                            (name == 'pi_logits' and index == parameter.numel()-1) or
                            (name == 'chol_D' and hasattr(model, 'link_names'))):
                        continue
                    slope = float(derivative.detach().reshape(-1)[index])
                    if not math.isfinite(slope) or slope == 0:
                        continue
                    step = -float(target.detach())/slope
                    current = float(parameter.detach().reshape(-1)[index])
                    if not math.isfinite(step) or abs(step) > 1e-4*(1+abs(current)):
                        continue
                    spacing = abs(math.nextafter(current, math.inf)-current)
                    if spacing == 0 or abs(step) < 2*spacing:
                        continue
                    proposals.append((abs(step)/spacing, name, parameter, index, step))
            proposals.sort(key=lambda row: row[0], reverse=True)
            retained = baseline
            accepted = None
            for _, name, parameter, index, step in proposals[:3]:
                model.load_state_dict(baseline)
                attempted_candidates += 1
                try:
                    with torch.no_grad():
                        parameter.reshape(-1)[index].add_(step)
                    model_evaluations += 1
                    score = _score_diagnostics(model, call)
                    loss = -score['evaluated_loglik']
                    if (loss <= original_loss+rounding and loss <= best_loss+rounding
                            and math.isfinite(score['max_abs_score'])
                            and score['max_abs_score'] < best_score
                            and not score['numerical_guard_active']):
                        best_loss, best_score = loss, score['max_abs_score']
                        retained = deepcopy(model.state_dict())
                        accepted = {'iteration': iteration+1, 'parameter': name,
                                    'index': index, 'step': step,
                                    'loglik': -loss, 'max_abs_score': best_score}
                except (RuntimeError, ValueError, FloatingPointError) as exc:
                    errors.append(str(exc))
                finally:
                    model.load_state_dict(retained)
            baseline = retained
            if accepted is None:
                break
            trace.append(accepted)
        except (RuntimeError, ValueError, FloatingPointError) as exc:
            errors.append(str(exc))
            model.load_state_dict(baseline)
            break
    model.load_state_dict(baseline)
    return {'precision_rounding_score_trace': trace,
            'precision_rounding_score_errors': errors,
            'precision_rounding_score_initial': initial['max_abs_score'],
            'precision_rounding_score_final': best_score,
            'precision_rounding_score_iterations_attempted': attempted_iterations,
            'precision_rounding_score_candidates_attempted': attempted_candidates,
            'precision_rounding_score_iterations_accepted': len(trace),
            'precision_rounding_score_model_evaluations': model_evaluations,
            'precision_rounding_score_max_steps': 4,
            'precision_rounding_score_candidates_per_step': 3}


def _beta_joint_score_polish(model, tensors, rounding, score_tol=1e-4):
    """Search representable nuisance steps using the full canonical score.

    Location columns below floating-point resolution stay fixed. A truncated
    SVD supplies a search step only; actual likelihood and every canonical
    score are checked, and unmodified information independently certifies fits.
    """
    from ._fit import _score_diagnostics
    coordinates=BetaCoordinates(model,tensors)
    call=coordinates.call
    initial=_score_diagnostics(model,call)
    best_loss=-initial['evaluated_loglik']
    original_loss=best_loss
    best_score=initial['max_abs_score']
    trace,errors=[],[]
    iterations,candidates,objective_evaluations,correction_evaluations,correction_iterations=0,0,0,0,0
    baseline=deepcopy(model.state_dict())
    limited=_beta_location_resolution(model,call,score_tol)
    work_estimate=(tensors['Y'].numel() if hasattr(model,'link_names') else tensors['y'].numel())*coordinates.size**2
    eligible=(coordinates.allowed and work_estimate<=20_000_000 and not initial['numerical_guard_active']
        and best_score>score_tol and any(row['conditional_resolution_limited'] for row in limited))
    if eligible:
        for iteration in range(3):
            try:
                coordinates=BetaCoordinates(model,tensors)
                bases={name:p.detach().clone() for name,p in model.named_parameters()}
                flat=torch.cat([bases[name].reshape(-1)[indices]
                    for name,indices,_,_ in coordinates.specs]).requires_grad_(True)
                def parameters(values):
                    updated=dict(bases)
                    for name,indices,start,count in coordinates.specs:
                        updated[name]=bases[name].reshape(-1).scatter(
                            0,indices,values[start:start+count]).reshape(bases[name].shape)
                    return updated
                def objective(values):
                    nonlocal objective_evaluations
                    objective_evaluations+=1
                    return torch.func.functional_call(model,parameters(values),call)
                value=objective(flat)
                gradient=torch.autograd.grad(value,flat)[0]
                hessian=torch.autograd.functional.hessian(objective,flat)
                hessian=(hessian+hessian.T)/2
                if not bool(torch.isfinite(hessian).all() and torch.isfinite(gradient).all()):
                    raise FloatingPointError('non-finite canonical score Jacobian')
                movable=torch.tensor([not name.endswith('.beta3[0]') for name in coordinates.names],
                    dtype=torch.bool,device=flat.device)
                scale=hessian.diag().abs().clamp_min(1e-12).rsqrt()[movable]
                matrix=(hessian[:,movable]*scale).detach()
                left,singular,right=torch.linalg.svd(matrix,full_matrices=False)
                active=singular>singular.max()*1e-14
                if not bool(active.any()): break
                solution=right[active].T@((left[:,active].T@(-gradient.detach()))/singular[active])
                step=torch.zeros_like(flat)
                step[movable]=solution*scale
                if not bool(torch.isfinite(step).all()): break
                # This stage resolves rounding, rather than taking large model-search steps.
                if bool((step.abs()>1e-4*(1+flat.detach().abs())).any()): break
                iterations+=1
                retained=baseline
                accepted=None
                for exponent in range(4):
                    model.load_state_dict(baseline)
                    candidates+=1
                    try:
                        with torch.no_grad():
                            proposed=parameters(flat.detach()+step.detach()*(.5**exponent))
                            for name,p in model.named_parameters():
                                p.copy_(proposed[name])
                        correction=_beta_rounding_score_polish(model,call,rounding,score_tol)
                        correction_evaluations+=correction['precision_rounding_score_model_evaluations']
                        correction_iterations+=correction['precision_rounding_score_iterations_attempted']
                        objective_evaluations+=1
                        score=_score_diagnostics(model,call)
                        loss=-score['evaluated_loglik']
                        if (math.isfinite(score['max_abs_score']) and not score['numerical_guard_active']
                                and loss<=original_loss+rounding and loss<=best_loss+rounding
                                and score['max_abs_score']<best_score):
                            best_loss,best_score=loss,score['max_abs_score']
                            retained=deepcopy(model.state_dict())
                            accepted={'iteration':iteration+1,'backtracking_exponent':exponent,
                                'search_rank':int(active.sum()),'loglik':-loss,
                                'max_abs_score':best_score,'location_correction':correction}
                            break
                    except (RuntimeError,ValueError,FloatingPointError) as exc:
                        errors.append(str(exc))
                    finally:
                        model.load_state_dict(retained)
                baseline=retained
                if accepted is None: break
                trace.append(accepted)
                if best_score<=score_tol: break
            except (RuntimeError,ValueError,FloatingPointError) as exc:
                errors.append(str(exc));model.load_state_dict(baseline);break
    model.load_state_dict(baseline)
    return {'precision_joint_score_trace':trace,'precision_joint_score_errors':errors,
        'precision_joint_score_initial':initial['max_abs_score'],'precision_joint_score_final':best_score,
        'precision_joint_score_iterations_attempted':iterations,
        'precision_joint_score_candidates_attempted':candidates,
        'precision_joint_score_objective_evaluations':objective_evaluations,
        'precision_joint_score_location_correction_evaluations':correction_evaluations,
        'precision_joint_score_location_iterations_attempted':correction_iterations,
        'precision_joint_score_screening_model_evaluations':1+int(any(
            isinstance(link,BetaLink) and link.beta3.requires_grad for link in model.modules())),
        'precision_joint_score_evaluation_scope':'canonical_objective_and_candidate_full_score_excluding_screening_and_location_correction',
        'precision_joint_score_max_steps':3,'precision_joint_score_candidates_per_step':4,
        'precision_joint_score_svd_relative_cutoff':1e-14}


def polish_beta_stationarity(model, tensors, tol):
    """Retain the original candidate if optimizer coordinates are invalid."""
    original = deepcopy(model.state_dict())
    try:
        return _polish_beta_stationarity(model, tensors, tol)
    except (RuntimeError, ValueError, FloatingPointError) as exc:
        model.load_state_dict(original)
        multivariate = hasattr(model, 'link_names')
        call = ((tensors['X'], tensors['Z'], tensors['Y'], tensors['subject_idx'], tensors['N'])
                if multivariate else
                (tensors['X'], tensors['Z'], tensors['y'], tensors['time_obs'],
                 tensors['subject_idx'], tensors['N'], tensors['W'], tensors.get('cor_time_obs')))
        from ._fit import _score_diagnostics
        try:
            score = _score_diagnostics(model, call)
        except (RuntimeError, ValueError, FloatingPointError):
            score = {'evaluated_loglik': -math.inf, 'score_satisfied': False}
        diagnostic = dict(score, likelihood_stable=False, precision_polish='failed_beta_coordinates',
                          precision_polish_error=str(exc))
        model._optimization_diagnostics = diagnostic
        return {'loglik': score['evaluated_loglik'], 'converged': False,
                'iterations': 0, 'diagnostics': diagnostic}


def _polish_beta_stationarity(model, tensors, tol):
    """Refine beta models without relaxing canonical score certification.

    Work is bounded to 64 identified coordinates, two 50-iteration LBFGS
    rounds and twelve curvature steps. Each accepted state is finite and
    nonworsening in the original likelihood. Failure retains a usable state
    with an explicit nonconvergence diagnosis.
    """
    from ._fit import _score_diagnostics
    original = deepcopy(model.state_dict())
    coordinates = BetaCoordinates(model, tensors)
    if not coordinates.allowed:
        skipped = {'precision_polish': 'skipped_parameter_limit',
                   'precision_free_parameters': coordinates.size,
                   'precision_certified': False}
        model._optimization_diagnostics = {**getattr(model, '_optimization_diagnostics', {}), **skipped}
        return skipped
    work_estimate = (tensors['Y'].numel() if hasattr(model, 'link_names') else tensors['y'].numel()) * coordinates.size**2
    if work_estimate > 20_000_000:
        skipped = {'precision_polish': 'skipped_curvature_work_limit',
                'precision_free_parameters': coordinates.size,
                'precision_curvature_work_estimate': work_estimate,
                'precision_curvature_work_limit': 20_000_000,
                'precision_certified': False}
        model._optimization_diagnostics = {**getattr(model, '_optimization_diagnostics', {}), **skipped}
        return skipped
    flat = coordinates.initial.detach().requires_grad_(True)
    initial_loss = float(model(*coordinates.call).detach())
    rounding = max(1e-10, 64*torch.finfo(torch.float64).eps*abs(initial_loss))
    best_state, best_loss = original, initial_loss
    best_score = _score_diagnostics(model, coordinates.call)['max_abs_score']
    trace, error, positive_information = [], '', False
    converged = False
    certified_state = None
    rounding_diagnostics, joint_diagnostics = {}, {}
    final_information = {}
    n_evaluations = 0
    lbfgs_iterations, lbfgs_rounds_attempted = 0, 0
    newton_gains = []

    def objective(values):
        nonlocal n_evaluations
        n_evaluations += 1
        return coordinates.objective(values)

    def retain(values):
        nonlocal best_state, best_loss, best_score
        value = objective(values)
        if not bool(torch.isfinite(value)): raise FloatingPointError('non-finite beta refinement likelihood')
        coordinates.apply(values)
        score = _score_diagnostics(model, coordinates.call)
        actual = -score['evaluated_loglik']
        if (actual <= initial_loss+rounding and _prefer_beta_precision_candidate(
                actual, score['max_abs_score'], best_loss, best_score, rounding)):
            best_state = deepcopy(model.state_dict()); best_loss = actual; best_score = score['max_abs_score']
        return value, score

    def lbfgs_fallback():
        nonlocal flat, lbfgs_iterations, lbfgs_rounds_attempted
        round_index = lbfgs_rounds_attempted
        hessian = torch.autograd.functional.hessian(objective, flat)
        if not bool(torch.isfinite(hessian).all()): raise FloatingPointError('non-finite beta curvature')
        # This floor is an optimizer metric, never a likelihood bound.
        scale = hessian.diag().abs().clamp_min(1e-12).rsqrt().detach()
        origin = flat.detach()
        normalized = torch.zeros_like(flat, requires_grad=True)
        optimizer = torch.optim.LBFGS([normalized], max_iter=50, history_size=30,
            line_search_fn='strong_wolfe', tolerance_change=1e-15, tolerance_grad=1e-12)
        def closure():
            optimizer.zero_grad()
            loss = objective(origin+scale*normalized)/max(int(tensors['N']), 1)
            loss.backward()
            return loss
        lbfgs_rounds_attempted += 1
        try:
            optimizer.step(closure)
        finally:
            round_iterations = int(optimizer.state.get(normalized, {}).get('n_iter', 0))
            lbfgs_iterations += round_iterations
        flat = (origin+scale*normalized).detach().requires_grad_(True)
        value, score = retain(flat)
        trace.append({'stage': 'centered_beta_scaled_lbfgs', 'round': round_index+1,
                      'iterations': round_iterations,
                      'loglik': -float(value.detach()), 'max_abs_score': score['max_abs_score']})

    try:
        # Check the existing warm start before additional ultra-tight LBFGS
        # refinement can move it towards a weak-information limit. The same
        # two bounded LBFGS rounds remain available when Newton stalls.
        for iteration in range(12):
            value = objective(flat)
            gradient = torch.autograd.grad(value, flat)[0]
            hessian = torch.autograd.functional.hessian(objective, flat)
            hessian = (hessian+hessian.T)/2
            if not bool(torch.isfinite(hessian).all() and torch.isfinite(gradient).all()):
                raise FloatingPointError('non-finite beta curvature or score')
            step, curvature_diagnostics = _beta_curvature_direction(hessian, gradient, tol)
            positive_information = curvature_diagnostics['positive_information']
            _, score = retain(flat)
            row = {'stage': 'centered_beta_newton', 'loglik': -float(value.detach()),
                'max_abs_score': score['max_abs_score'], **curvature_diagnostics}
            trace.append(row)
            gain = curvature_diagnostics.get('predicted_remaining_loglik_gain', max(0., float((gradient*step).sum().detach())*.5))
            row['predicted_remaining_loglik_gain' if positive_information
                else 'predicted_damped_metric_gain'] = gain
            # Resolve canonical rounding before taking another curvature step.
            # Otherwise a nearly stationary interior point can be pushed into
            # a weak-information limit solely because its location score is rounded.
            if (positive_information and gain<=tol and not score['score_satisfied']
                    and not joint_diagnostics):
                rounding_diagnostics=_beta_rounding_score_polish(model,coordinates.call,rounding)
                joint_diagnostics=_beta_joint_score_polish(model,tensors,rounding)
                coordinates=BetaCoordinates(model,tensors)
                flat=coordinates.initial.detach().requires_grad_(True)
                value=objective(flat)
                gradient=torch.autograd.grad(value,flat)[0]
                hessian=torch.autograd.functional.hessian(objective,flat)
                hessian=(hessian+hessian.T)/2
                step,final_information=_beta_curvature_direction(hessian,gradient,tol)
                positive_information=final_information['positive_information']
                score=_score_diagnostics(model,coordinates.call)
                corrected_loss=-score['evaluated_loglik']
                if (corrected_loss<=initial_loss+rounding and _prefer_beta_precision_candidate(
                        corrected_loss,score['max_abs_score'],best_loss,best_score,rounding)):
                    best_state=deepcopy(model.state_dict())
                    best_loss,best_score=corrected_loss,score['max_abs_score']
                gain=final_information.get('predicted_remaining_loglik_gain',max(0.,float((gradient*step).sum().detach())*.5))
                final_information['predicted_remaining_loglik_gain']=gain
                trace.append({'stage':'canonical_joint_score_recheck',
                    'loglik':score['evaluated_loglik'],'max_abs_score':score['max_abs_score'],
                    **final_information})
            if positive_information and score['score_satisfied'] and gain <= tol:
                canonical_information = _beta_original_information(model, coordinates.call)
                row['canonical_information'] = canonical_information
                if canonical_information['positive_information']:
                    certified_state=deepcopy(model.state_dict())
                    converged = True; break
            # Preserve the alternative optimizer budget for non-local or
            # slow Newton trajectories. Forecast using two observed gain
            # contraction ratios, never a data/case-specific threshold.
            newton_gains.append(gain)
            remaining = 12-iteration-1
            insufficient = False
            if len(newton_gains) >= 3 and gain > tol:
                recent = newton_gains[-3:]
                contraction = max(recent[1]/max(recent[0], 1e-300),
                                  recent[2]/max(recent[1], 1e-300))
                insufficient = contraction >= 1. or gain*contraction**remaining > tol
            if lbfgs_rounds_attempted < 2 and (not positive_information or insufficient):
                row['fallback_reason'] = ('nonpositive_search_information' if not positive_information
                                          else 'newton_gain_forecast_exceeds_remaining_budget')
                coordinates.apply(flat)
                lbfgs_fallback()
                newton_gains.clear()
                continue
            accepted = False
            for exponent in range(16):
                candidate = (flat-step*(.5**exponent)).detach().requires_grad_(True)
                try:
                    candidate_value = objective(candidate)
                    candidate_gradient = torch.autograd.grad(candidate_value, candidate)[0]
                except (FloatingPointError, ValueError): continue
                if (bool(torch.isfinite(candidate_value) and torch.isfinite(candidate_gradient).all())
                        and candidate_value <= value+rounding):
                    _, candidate_score = retain(candidate)
                    if _prefer_beta_precision_candidate(
                            -candidate_score['evaluated_loglik'], candidate_score['max_abs_score'],
                            -score['evaluated_loglik'], score['max_abs_score'], rounding):
                        flat = candidate; accepted = True; break
            if not accepted:
                if lbfgs_rounds_attempted < 2:
                    # Candidate evaluation applies trial states to the model.
                    # Restore the current iterate before starting a fallback.
                    coordinates.apply(flat)
                    lbfgs_fallback()
                    newton_gains.clear()
                    continue
                error = ('no improving centered beta curvature step' if positive_information
                         else 'no improving damped beta step under weak information'); break
        if not converged and not error: error = 'beta precision iteration limit'
    except (RuntimeError, ValueError, FloatingPointError) as exc:
        error = str(exc)
    if converged:
        model.load_state_dict(certified_state)
    else:
        model.load_state_dict(best_state)
    if not converged and not joint_diagnostics:
        rounding_diagnostics=_beta_rounding_score_polish(model,coordinates.call,rounding)
        joint_diagnostics=_beta_joint_score_polish(model,tensors,rounding)
    score = _score_diagnostics(model, coordinates.call)
    final_loss = -score['evaluated_loglik']
    stable = math.isfinite(final_loss) and final_loss <= initial_loss+rounding
    if not stable:
        model.load_state_dict(original); score = _score_diagnostics(model, coordinates.call)
        converged = False; error = 'beta refinement did not preserve initial likelihood'
    # The certificate always belongs to the exact returned canonical state,
    # including restoration and representable-score corrections. A chart
    # certificate is useful for steps, but its normalized cutoff is not
    # invariant under the non-diagonal beta coordinate transformation.
    optimizer_information = final_information
    final_information = _beta_original_information(model, coordinates.call)
    positive_information = final_information['positive_information']
    # An accepted last step or final score correction also needs a fresh
    # stopping check. This adds no search step or iteration allowance.
    if stable and score['score_satisfied'] and positive_information and error in ('', 'beta precision iteration limit'):
        final_chart = BetaCoordinates(model, tensors)
        point = final_chart.initial.detach().requires_grad_(True)
        loss = final_chart.objective(point)
        gradient = torch.autograd.grad(loss, point)[0]
        hessian = torch.autograd.functional.hessian(final_chart.objective, point)
        step, optimizer_information = _beta_curvature_direction((hessian+hessian.T)/2, gradient, tol)
        final_gain = optimizer_information.get('predicted_remaining_loglik_gain', max(0., float((gradient*step).sum().detach())*.5))
        optimizer_information['predicted_remaining_loglik_gain'] = final_gain
        converged = bool(optimizer_information['positive_information'] and final_gain <= tol)
        if converged: error = ''
    else:
        converged = False
    if not positive_information and not error:
        error = 'canonical beta information certificate failed'
    diagnostic = dict(score, likelihood_stable=converged, precision_polish='centered_beta_scaled_lbfgs_newton',
        precision_free_parameters=coordinates.size, precision_positive_information=positive_information,
        precision_polish_error=error, precision_polish_trace=trace,
        precision_objective_evaluations=n_evaluations, precision_lbfgs_rounds=2,
        precision_objective_evaluation_scope='optimizer_coordinate_objective_only',
        precision_lbfgs_rounds_attempted=lbfgs_rounds_attempted,
        precision_lbfgs_iterations=lbfgs_iterations, precision_stage_count=len(trace),
        precision_certified=converged,
        precision_curvature_work_estimate=work_estimate, precision_curvature_work_limit=20_000_000,
        precision_lbfgs_maxiter_per_round=50, precision_newton_maxiter=12,
        precision_likelihood_rounding_tolerance=rounding,
        precision_plateau_selection='canonical_score_within_likelihood_rounding',
        precision_loglik_gain=score['evaluated_loglik']+initial_loss,
        precision_final_information=final_information,
        precision_final_optimizer_information=optimizer_information,
        **rounding_diagnostics,**joint_diagnostics)
    if not converged:
        try:
            diagnostic['precision_location_resolution'] = _beta_location_resolution(
                model, coordinates.call, score.get('score_tol', 1e-4))
        except (RuntimeError, ValueError, FloatingPointError) as exc:
            diagnostic['precision_location_resolution_error'] = str(exc)
    model._optimization_diagnostics = diagnostic
    return {'loglik': score['evaluated_loglik'], 'converged': converged,
            'iterations': lbfgs_iterations+sum(row['stage'] == 'centered_beta_newton' for row in trace)
                +rounding_diagnostics.get('precision_rounding_score_iterations_attempted', 0)
                +joint_diagnostics.get('precision_joint_score_iterations_attempted', 0)
                +joint_diagnostics.get('precision_joint_score_location_iterations_attempted', 0),
            'diagnostics': diagnostic}
