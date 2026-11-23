"""Data-based directions for splitting a fitted continuous-marker mixture."""
import torch


def posterior_trajectory_geometry(model, tensors, source_classes):
    """Return posterior-weighted coefficient directions, without external labels.

    Sufficient statistics use O(N p^2) memory rather than scanning all rows for
    every subject. The model is the unperturbed expanded mixture; duplicated
    components are combined before estimating a source component's geometry.
    This supplies optimizer starts only, never a likelihood term or certificate.
    """
    n,p=int(tensors['N']),int(model.p)
    rows=int(tensors['X'].shape[0])
    # Conservative temporary-storage/work proxies include linear algebra
    # workspaces and CPU/GPU copies; this is an initializer, not the main fit.
    extra_bytes=8*(8*n*p*p+5*n*p+3*n*model.K+3*rows*(p+model.M+3))
    work=n*p**3+rows*p*p
    diagnostic={'estimated_extra_bytes':extra_bytes,'memory_limit_bytes':256*1024**2,
        'work_estimate':work,'work_limit':50_000_000,'skip_reason':''}
    model._trajectory_geometry_diagnostics=diagnostic
    if extra_bytes>diagnostic['memory_limit_bytes'] or work>diagnostic['work_limit']:
        diagnostic['skip_reason']='geometry_resource_budget';return None
    if not all(name in {'linear', 'beta', 'splines'} for name in model.link_names):
        diagnostic['skip_reason']='unsupported_marker_link'
        return None
    if not 1 < source_classes < model.K or model.p < 1:
        diagnostic['skip_reason']='not_a_fitted_mixture_expansion'
        return None
    # Duplicated components are the intentional input to this initializer.
    # Their identifiability guard must prevent result acceptance, not prevent
    # combining copied posteriors and constructing separating directions.
    guards = [reason for reason in model.numerical_guard_reasons()
              if reason != 'identical_mixture_components']
    if guards:
        diagnostic['skip_reason']='numerical_guard_active';return None
    with torch.no_grad():
        call=tuple(tensors[k] for k in ('X','Z','Y','subject_idx','N'))
        expanded=model.posterior_probs(*call).detach().cpu().double()
        parent=model._component_split_diagnostics['split_parent_component']
        probabilities=expanded[:,:source_classes].clone()
        probabilities[:,parent]+=expanded[:,source_classes:].sum(dim=1)
        transformed,_=model._transform_continuous_links(tensors['Y'])
        sigma=model.log_sigma.exp()
        loadings=model._loadings()
        weights=loadings.square()/sigma.square()
        latent=((transformed-model._intercepts())/loadings*weights).sum(dim=1)/weights.sum()
        x=tensors['X'].detach().cpu().double()
        y=latent.detach().cpu().double()
        ids=tensors['subject_idx'].detach().cpu()
        xtx=torch.zeros((n,p,p),dtype=torch.float64)
        xty=torch.zeros((n,p),dtype=torch.float64)
        for start in range(0,len(x),16384):
            stop=start+16384
            block=x[start:stop]
            xtx.index_add_(0,ids[start:stop],block[:,:,None]*block[:,None,:])
            xty.index_add_(0,ids[start:stop],block*y[start:stop,None])
        coefs=(torch.linalg.pinv(xtx,hermitian=True)@xty[:,:,None]).squeeze(-1)
        if not bool(torch.isfinite(coefs).all()):
            diagnostic['skip_reason']='nonfinite_subject_coefficients';return None
        feature_scale=coefs.std(dim=0,unbiased=False).clamp_min(1e-8)
        normalized=coefs/feature_scale
        geometry=[]
        for component in range(source_classes):
            w=probabilities[:,component]
            mass=w.sum()
            effective=mass.square()/w.square().sum().clamp_min(1e-30)
            if float(mass)<=0 or float(effective)<2:
                geometry.append(None); continue
            center=(normalized*w[:,None]).sum(dim=0)/mass
            residual=normalized-center
            covariance=(residual.T@(residual*w[:,None]))/mass
            values,vectors=torch.linalg.eigh((covariance+covariance.T)/2)
            directions=(vectors[:,values.argsort(descending=True)]*
                values[values.argsort(descending=True)].clamp_min(0).sqrt())*feature_scale[:,None]
            # Fix eigenvector signs for reproducible starts; class labels are unused.
            for axis in range(p):
                largest=directions[:,axis].abs().argmax()
                if directions[largest,axis]<0: directions[:,axis].neg_()
            geometry.append({'directions':directions,'effective_subjects':float(effective)})
        return geometry


def _split_link_location(model):
    """Return trainable location parameters for the active continuous links."""
    if not (model.M > 1 or model.has_non_linear_links):
        return None, 'reference_rebase_inactive_link_path'
    if len(model.link_names) != model.M or len(model.link_fns) != model.M:
        return None, 'unsupported_marker_link'
    locations = []
    for name, link in zip(model.link_names, model.link_fns):
        if name == 'linear':
            location = getattr(link, 'intercept', None)
        elif name == 'beta':
            location = getattr(link, 'beta3', None)
            if not getattr(link, '_range_fitted', False):
                return None, 'link_range_unfitted'
        elif name == 'splines':
            location = getattr(link, 'raw_coef', None)
            if not getattr(link, '_knots_fitted', False):
                return None, 'link_range_unfitted'
        else:
            return None, 'unsupported_marker_link'
        if not isinstance(location, torch.nn.Parameter) or not location.requires_grad:
            return None, 'link_location_fixed'
        if location.numel() < 1 or not bool(torch.isfinite(location).all()):
            return None, 'nonfinite_link_location'
        locations.append(location)
    return locations, ''


def _split_shift_limit(requested, before, after):
    """Bound ordinary rounding while rejecting materially distorted shifts.

    The absolute bound accounts for operands in latent units. The relative
    cap prevents large operands from hiding a requested displacement. These
    initializer checks do not change any likelihood or convergence threshold.
    """
    eps = torch.finfo(requested.dtype).eps
    absolute = 64 * eps * (1 + before.abs() + after.abs() + requested.abs())
    relative = 64 * eps ** .5 * requested.abs()
    return torch.minimum(absolute, relative)


def _split_location_state_unchanged(model, before, expected_beta):
    """Only the proposed beta values and link locations may change."""
    current = model.state_dict()
    if current.keys() != before.keys() or not torch.equal(model.beta.detach(), expected_beta):
        return False
    allowed = {}
    for marker, name in enumerate(model.link_names):
        coordinate = {'linear': 'intercept', 'beta': 'beta3', 'splines': 'raw_coef'}[name]
        allowed[f'link_fns.{marker}.{coordinate}'] = name
    for name, value in current.items():
        if name == 'beta':
            continue
        if name in allowed:
            if allowed[name] == 'splines' and not torch.equal(value[1:], before[name][1:]):
                return False
        elif not torch.equal(value, before[name]):
            return False
    return True


def _verify_split_location_rebase(model, tensors, before, delta):
    """Check the actual links on every observation with bounded temporary memory.

    A shift smaller than the represented link values can be lost to cancellation.
    Bound ordinary operand rounding and cap error relative to the requested
    displacement, so an unrepresentable start falls back to the random start.
    These are roundoff checks for an initializer, never convergence thresholds.
    """
    max_location_error = 0.
    for marker, (name, link) in enumerate(zip(model.link_names, model.link_fns)):
        if name in {'linear', 'beta'}:
            key = 'intercept' if name == 'linear' else 'beta3'
            location = getattr(link, key)
            old = before[f'link_fns.{marker}.{key}']
            scale = link._scale().detach()
            actual = (location - old) / scale
        else:
            location = link.raw_coef[0]
            old = before[f'link_fns.{marker}.raw_coef'][0]
            actual = old - location
        requested = delta.to(dtype=actual.dtype, device=actual.device)
        error = (actual - requested).abs()
        if name in {'linear', 'beta'}:
            limit = _split_shift_limit(requested, old / scale, location / scale)
        else:
            limit = _split_shift_limit(requested, old, location)
        if (not bool(torch.isfinite(actual).all())
                or (float(delta) != 0. and float(requested) == 0.)
                or (float(requested) != 0. and not bool((actual * requested > 0).all()))
                or not bool((error <= limit).all())):
            return 'reference_link_location_shift_mismatch', {}
        max_location_error = max(max_location_error, float(error.max()))
    after = {name: value.detach().clone() for name, value in model.state_dict().items()}
    rows = int(tensors['Y'].shape[0])
    max_shift_error, max_jacobian_error = 0., 0.
    for first in range(0, rows, 8192):
        observed = tensors['Y'][first:first + 8192]
        model.load_state_dict(before)
        original, original_jacobian = model._transform_continuous_links(observed)
        original, original_jacobian = original.detach().clone(), original_jacobian.detach().clone()
        model.load_state_dict(after)
        shifted, shifted_jacobian = model._transform_continuous_links(observed)
        if not all(bool(torch.isfinite(value).all()) for value in
                   (original, original_jacobian, shifted, shifted_jacobian)):
            return 'nonfinite_link_validation', {}
        shift = delta.to(dtype=shifted.dtype, device=shifted.device)
        if float(delta) != 0. and float(shift) == 0.:
            return 'reference_link_shift_mismatch', {}
        eps = torch.finfo(shifted.dtype).eps
        shift_error = (shifted - original + shift).abs()
        shift_limit = _split_shift_limit(shift, original, shifted)
        jacobian_error = (shifted_jacobian - original_jacobian).abs()
        jacobian_limit = 64 * eps * (1 + original_jacobian.abs())
        max_shift_error = max(max_shift_error, float(shift_error.max()))
        max_jacobian_error = max(max_jacobian_error, float(jacobian_error.max()))
        if not bool((shift_error <= shift_limit).all()):
            return 'reference_link_shift_mismatch', {}
        if not bool((jacobian_error <= jacobian_limit).all()):
            return 'reference_link_jacobian_mismatch', {}
    return '', {'split_direction_verified_rows': rows,
                'split_direction_max_location_shift_error': max_location_error,
                'split_direction_max_link_shift_error': max_shift_error,
                'split_direction_max_link_jacobian_error': max_jacobian_error}


def apply_posterior_trajectory_split(model, geometry, start_index, tensors=None):
    """Split copied components symmetrically, then identify their common location.

    When the reference component is copied, its intercept displacement belongs
    in the split too. A common link/beta location shift subsequently restores
    beta[0, 0] = 0 without changing any component's physical residual. Unsupported
    or numerically unrepresentable shifts leave the entire state unchanged.
    """
    diagnostic=model._component_split_diagnostics
    for name in tuple(diagnostic):
        if name.startswith('split_direction_'):
            diagnostic.pop(name)
    diagnostic['split_direction_skip_reason'] = ''
    def skip(reason):
        diagnostic['split_direction_skip_reason'] = reason
        return False
    parent=diagnostic['split_parent_component']
    source=diagnostic['split_source_classes']
    if geometry is None:
        return skip('geometry_unavailable')
    if geometry[parent] is None:
        return skip('component_geometry_unavailable')
    if not model.beta.requires_grad:
        return skip('beta_fixed')
    directions=geometry[parent]['directions']
    cycle=max(int(start_index)-1,0)//source
    if cycle>=3*model.p: return skip('split_bank_exhausted')
    axis=cycle % model.p
    amplitude=(.5,1.,2.)[(cycle//model.p)%3]
    direction=directions[:,axis].to(device=model.beta.device,dtype=model.beta.dtype)*amplitude
    if not bool(torch.isfinite(direction).all()) or float(direction.abs().max())==0:
        return skip('invalid_split_direction')
    requires_rebase = parent == 0 and float(direction[0]) != 0.
    if parent == 0 and float(model.beta[0, 0].detach()) != 0.:
        return skip('reference_intercept_not_identified')
    if requires_rebase:
        _, reason = _split_link_location(model)
        if reason:
            return skip(reason)
        if tensors is None or 'Y' not in tensors or 'X' not in tensors:
            return skip('split_validation_input_missing')
        X, Y = tensors['X'], tensors['Y']
        if (X.ndim != 2 or Y.ndim != 2 or len(X) != len(Y) or len(Y) == 0
                or X.shape[1] != model.p or Y.shape[1] != model.M
                or not bool(torch.isfinite(X).all() and torch.isfinite(Y).all())
                or not bool((X[:, 0] == 1).all())):
            return skip('invalid_split_validation_input')
    before = {name: value.detach().clone() for name, value in model.state_dict().items()}
    if not all(bool(torch.isfinite(value).all()) for value in before.values()):
        return skip('nonfinite_initial_state')
    # Link evaluation may populate observation-basis caches. Preserve these too,
    # so a failed start cannot leave a cache or range flag from the trial behind.
    cache_names = ('_range_fitted', '_knots_fitted', '_basis_cache_key',
                   '_basis_cache', '_basis_cache_input')
    runtime = [(link, {name: getattr(link, name) for name in cache_names if hasattr(link, name)})
               for link in model.link_fns]
    copies=[parent,*range(source,model.K)]
    offsets=torch.linspace(-1.,1.,len(copies),device=model.beta.device,dtype=model.beta.dtype)
    validation = {}
    failure_reason = 'split_numeric_failure'
    try:
        with torch.no_grad():
            for offset,component in zip(offsets,copies):
                model.beta[component].add_(offset*direction)
            delta = model.beta[0, 0].detach().clone() if parent == 0 else model.beta.new_zeros(())
            if requires_rebase:
                split_intercepts = model.beta[:, 0].detach().clone()
                model.beta[:, 0].sub_(delta)
                error = (model.beta[:, 0] - split_intercepts + delta).abs()
                if not bool((error <= _split_shift_limit(delta, split_intercepts, model.beta[:, 0])).all()):
                    model.load_state_dict(before)
                    return skip('reference_beta_shift_mismatch')
                # Import at use time: _multlcmm owns the canonical link shift
                # and imports this initializer during its own module setup.
                from ._multlcmm import _shift_link_location
                failure_reason = 'reference_location_shift_failed'
                expected_beta = model.beta.detach().clone()
                _shift_link_location(model, delta)
                if not _split_location_state_unchanged(model, before, expected_beta):
                    model.load_state_dict(before)
                    return skip('reference_rebase_changed_other_coordinates')
            model.beta[0,0]=0.
            if not all(bool(torch.isfinite(value).all()) for value in model.state_dict().values()):
                model.load_state_dict(before)
                return skip('nonfinite_split_state')
            if requires_rebase:
                failure_reason = 'reference_link_validation_failed'
                reason, validation = _verify_split_location_rebase(model, tensors, before, delta)
                if reason:
                    model.load_state_dict(before)
                    return skip(reason)
    except Exception as error:
        model.load_state_dict(before)
        diagnostic['split_direction_error'] = f'{type(error).__name__}: {error}'
        return skip(failure_reason)
    finally:
        for link, saved in runtime:
            for name in cache_names:
                if name in saved:
                    setattr(link, name, saved[name])
                elif hasattr(link, name):
                    delattr(link, name)
    diagnostic.update(split_direction_method='posterior_weighted_subject_coefficients',
        split_direction_axis=axis,split_direction_amplitude=amplitude,
        split_direction_effective_subjects=geometry[parent]['effective_subjects'],
        split_direction_location_rebase=requires_rebase,
        split_direction_location_delta=float(delta), **validation)
    return True
