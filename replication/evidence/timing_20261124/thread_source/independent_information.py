"""Read-only information checks; no ridge, damping, or engine precision code."""
from __future__ import annotations


def information_certificate(information, normalize=False):
    import torch
    symmetric=(information+information.T)/2
    if not bool(torch.isfinite(symmetric).all()):
        return {'positive':False,'min_eigenvalue':None,'threshold':None,
                'raw_min_eigenvalue':None,'raw_max_eigenvalue':None,
                'method':'nonfinite_original_information'}
    raw_eigen=torch.linalg.eigvalsh(symmetric)
    diagonal=symmetric.diag().abs()
    safe_diagonal=torch.where(diagonal>0,diagonal,torch.ones_like(diagonal))
    scale=safe_diagonal.rsqrt() if normalize else torch.ones_like(diagonal)
    # Positive diagonal congruence preserves inertia. It changes parameter
    # units, never adds curvature. Beta coordinates can differ by >1e16.
    transformed=scale[:,None]*symmetric*scale[None,:]
    eigen=torch.linalg.eigvalsh(transformed)
    cutoff=max(1e-10,float(eigen[-1])*1e-12)
    return {'positive':bool(eigen[0]>cutoff),'min_eigenvalue':float(eigen[0]),
            'threshold':cutoff,'raw_min_eigenvalue':float(raw_eigen[0]),
            'raw_max_eigenvalue':float(raw_eigen[-1]),'scales':scale.tolist(),
            'method':'positive_diagonal_congruence_of_original_information' if normalize else 'raw_original_information',
            'ridge':0.,'damping':0.}
