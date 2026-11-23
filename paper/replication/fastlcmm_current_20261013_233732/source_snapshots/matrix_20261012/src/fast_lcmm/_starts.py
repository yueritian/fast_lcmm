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
    if model.numerical_guard_reasons():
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


def apply_posterior_trajectory_split(model, geometry, start_index):
    """Separate copied components along a data direction within the rep budget."""
    diagnostic=model._component_split_diagnostics
    parent=diagnostic['split_parent_component']
    source=diagnostic['split_source_classes']
    if geometry is None or geometry[parent] is None or not model.beta.requires_grad:
        return False
    directions=geometry[parent]['directions']
    cycle=max(int(start_index)-1,0)//source
    if cycle>=3*model.p: return False
    axis=cycle % model.p
    amplitude=(.5,1.,2.)[(cycle//model.p)%3]
    direction=directions[:,axis].to(device=model.beta.device,dtype=model.beta.dtype)*amplitude
    if not bool(torch.isfinite(direction).all()) or float(direction.abs().max())==0:
        return False
    copies=[parent,*range(source,model.K)]
    offsets=torch.linspace(-1.,1.,len(copies),device=model.beta.device,dtype=model.beta.dtype)
    with torch.no_grad():
        for offset,component in zip(offsets,copies):
            proposal=offset*direction
            # The first latent intercept is an identified constant. Leave it
            # fixed; other copies may have different intercepts as starts.
            if component==0: proposal=proposal.clone(); proposal[0]=0.
            model.beta[component].add_(proposal)
        model.beta[0,0]=0.
    diagnostic.update(split_direction_method='posterior_weighted_subject_coefficients',
        split_direction_axis=axis,split_direction_amplitude=amplitude,
        split_direction_effective_subjects=geometry[parent]['effective_subjects'])
    return True
