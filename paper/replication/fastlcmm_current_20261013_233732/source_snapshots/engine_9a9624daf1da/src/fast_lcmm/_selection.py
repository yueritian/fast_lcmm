"""Shared, label-free selection and diagnostics for all fitting entry points."""
from __future__ import annotations

from dataclasses import dataclass, field
import math
import numbers
import warnings

import numpy as np


class FitWarning(RuntimeWarning):
    """A returned fit needs attention; inspect its fit_diagnostics."""


class FitError(RuntimeError):
    """No numerically valid candidate could be returned."""

    def __init__(self, message, candidate_diagnostics=()):
        super().__init__(message)
        self.candidate_diagnostics = list(candidate_diagnostics)


class FitDiagnosticsMixin:
    @property
    def fit_status(self):
        diagnostic = getattr(self, 'fit_diagnostics', {})
        return diagnostic.get('fit_status', 'legacy_diagnostics_unavailable')

    @property
    def numerically_converged(self):
        return self.conv == 1

    @property
    def fit_warnings(self):
        return tuple(getattr(self, 'fit_diagnostics', {}).get('warning_codes', ()))


def validate_selection_controls(ng, selection_policy, class_support_policy, min_class_prop):
    if selection_policy not in {'converged', 'highest_loglik'}:
        raise ValueError("selection_policy must be 'converged' or 'highest_loglik'")
    if class_support_policy not in {'warn', 'filter'}:
        raise ValueError("class_support_policy must be 'warn' or 'filter'")
    if (isinstance(min_class_prop, bool) or not isinstance(min_class_prop, numbers.Real)
            or not math.isfinite(min_class_prop) or not 0 <= min_class_prop < 1/ng):
        raise ValueError('min_class_prop must be finite and satisfy 0 <= min_class_prop < 1/ng')


def posterior_diagnostics(probabilities, ng, min_class_prop):
    pp = np.asarray(probabilities)
    valid = (pp.ndim == 2 and pp.shape[0] > 0 and pp.shape[1] == ng
             and np.isfinite(pp).all() and (pp >= 0).all() and (pp <= 1+1e-7).all()
             and np.allclose(pp.sum(axis=1), 1., atol=1e-6, rtol=1e-6))
    if not valid:
        return {'posterior_valid': False, 'class_support_satisfied': False,
                'min_class_prop': np.nan, 'max_class_prop': np.nan}
    proportions = pp.mean(axis=0)
    return {'posterior_valid': True,
            'class_support_satisfied': bool(proportions.min() >= min_class_prop),
            'min_class_prop': float(proportions.min()), 'max_class_prop': float(proportions.max()),
            'hard_class_counts': np.bincount(pp.argmax(axis=1), minlength=ng).tolist()}


@dataclass
class Candidate:
    loglik: float
    state: object
    converged: bool
    niter: int
    source_rep: int
    support: dict
    metadata: dict = field(default_factory=dict)


class CandidateBank:
    """Bound state retention without discarding the best converged candidate.

    Keep the highest likelihood states in each convergence/support group.
    Selection and class-size policies are independent of optimizer tolerances.
    No ground-truth labels or reference-model outputs enter this class.
    """

    def __init__(self, selection_policy='converged', class_support_policy='warn', keep=3,
                 grouping_metadata=None):
        self.selection_policy = selection_policy
        self.class_support_policy = class_support_policy
        self.keep = keep
        self.grouping_metadata = grouping_metadata
        self.candidates = []
        self.diagnostics = []

    def add(self, loglik, state, converged, niter, source_rep, support, metadata=None):
        valid = math.isfinite(loglik) and support['posterior_valid']
        summary = {'loglik': float(loglik), 'converged': bool(converged),
                   'source_rep': source_rep, 'niter': niter, **support,
                   **(metadata or {}).get('score', {})}
        self.diagnostics.append(summary)
        if not valid:
            return
        candidate = Candidate(float(loglik), state, bool(converged), int(niter),
                              int(source_rep), dict(support), dict(metadata or {}))
        self.candidates.append(candidate)
        retained = []
        for conv in (False, True):
            for supported in (False, True):
                group = [c for c in self.candidates if c.converged == conv
                         and c.support['class_support_satisfied'] == supported]
                if self.grouping_metadata is None:
                    retained.extend(sorted(group, key=lambda c: c.loglik, reverse=True)[:self.keep])
                else:
                    branches = {c.metadata.get(self.grouping_metadata, 'primary') for c in group}
                    for branch in sorted(branches):
                        scoped = [c for c in group if c.metadata.get(self.grouping_metadata, 'primary') == branch]
                        retained.extend(sorted(scoped, key=lambda c: c.loglik, reverse=True)[:self.keep])
        self.candidates = retained

    def _eligible(self):
        if self.class_support_policy == 'filter':
            supported = [c for c in self.candidates if c.support['class_support_satisfied']]
            if supported:
                return supported, True
            return list(self.candidates), False
        return list(self.candidates), True

    def choose(self):
        candidates, constraint_satisfied = self._eligible()
        if not candidates:
            raise FitError('All starting points failed numerical validity checks.', self.diagnostics)
        converged = [c for c in candidates if c.converged]
        if self.selection_policy == 'converged' and converged:
            chosen = max(converged, key=lambda c: c.loglik)
            status = 'best_converged'
        else:
            chosen = max(candidates, key=lambda c: (c.loglik, c.converged))
            status = 'highest_loglik_requested' if self.selection_policy == 'highest_loglik' else 'no_converged_candidate'
        if not constraint_satisfied:
            status = 'class_support_filter_unsatisfied'
        return chosen, status, constraint_satisfied

    def finalists(self, limit):
        eligible, _ = self._eligible()
        # Refine high-likelihood alternatives even when a lower converged fit
        # is already available. This is search work, not result acceptance.
        return sorted(eligible, key=lambda c: c.loglik, reverse=True)[:limit]

    def report(self, chosen, status, constraint_satisfied, score):
        valid = [d for d in self.diagnostics if d['posterior_valid'] and math.isfinite(d['loglik'])]
        best_seen = max((d['loglik'] for d in valid), default=chosen.loglik)
        eligible = valid
        if self.class_support_policy == 'filter' and constraint_satisfied:
            eligible = [d for d in valid if d['class_support_satisfied']]
        best_unconverged = max((d['loglik'] for d in eligible if not d['converged']), default=-np.inf)
        gap = max(0., best_unconverged-chosen.loglik)
        codes = []
        if not chosen.converged:
            codes.append('not_converged')
        if not chosen.support['class_support_satisfied']:
            codes.append('small_posterior_class')
        if 0 in chosen.support.get('hard_class_counts', []):
            codes.append('empty_assigned_class')
        if not constraint_satisfied:
            codes.append('class_support_filter_unsatisfied')
        if score.get('numerical_guard_active', False):
            codes.append('numerical_guard_active')
        if gap > 1e-6:
            codes.append('higher_likelihood_unconverged_candidate')
        fit_status = ('not_converged' if not chosen.converged else
                      'constraint_unsatisfied' if not constraint_satisfied else
                      'converged_with_warnings' if codes else 'converged')
        return {'fit_status': fit_status, 'numerically_converged': chosen.converged,
                'selection_policy': self.selection_policy, 'selection_status': status,
                'class_support_policy': self.class_support_policy,
                'class_support_constraint_satisfied': constraint_satisfied,
                'class_support_satisfied': chosen.support['class_support_satisfied'],
                'selected_min_posterior_class_prop': chosen.support['min_class_prop'],
                'hard_class_counts': chosen.support.get('hard_class_counts', []),
                'best_valid_loglik_seen': best_seen,
                'best_eligible_loglik_seen': max((d['loglik'] for d in eligible), default=chosen.loglik),
                'best_unconverged_loglik': best_unconverged if math.isfinite(best_unconverged) else None,
                'unconverged_loglik_gap': gap,
                'global_optimum_certified': False,
                'selected_source_rep': chosen.source_rep,
                'warning_codes': codes, **score}


def warn_fit(diagnostics, model_name):
    codes = diagnostics.get('warning_codes', [])
    if codes:
        warnings.warn(f'{model_name}: {", ".join(codes)}. Inspect fit_diagnostics; '
                      'convergence does not certify a global optimum or statistical identifiability.',
                      FitWarning, stacklevel=3)
