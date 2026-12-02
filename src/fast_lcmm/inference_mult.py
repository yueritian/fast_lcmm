"""Read-only observed-information inference for continuous multivariate LCMMs.

The fitted model and its original input are required. This module never fits or
polishes parameters. Wald inference is conditional on the specified K and model.
The CPU float64 path is the reference; ordinal and random-slope models are not
supported here. Run large tasks under an external memory/time supervisor.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
from numbers import Integral, Real
import time
from typing import Callable

import numpy as np
import pandas as pd
from scipy.stats import norm
from scipy.linalg import solve as _symmetric_solve
import torch

from ._state import restore_model


@dataclass
class MultInference:
    """Inference output with explicit numerical status and covariance scales."""

    status: str
    diagnostics: dict = field(default_factory=dict)
    names: tuple[str, ...] = ()
    estimated_names: tuple[str, ...] = ()
    raw_values: np.ndarray = field(default_factory=lambda: np.empty(0))
    transforms: tuple[str, ...] = ()
    estimates: np.ndarray = field(default_factory=lambda: np.empty(0))
    information: np.ndarray = field(default_factory=lambda: np.empty((0, 0)))
    estimated_covariance: np.ndarray = field(default_factory=lambda: np.empty((0, 0)))
    reported_covariance: np.ndarray = field(default_factory=lambda: np.empty((0, 0)))
    derived_names: tuple[str, ...] = ()
    derived_values: np.ndarray = field(default_factory=lambda: np.empty(0))
    derived_covariance: np.ndarray = field(default_factory=lambda: np.empty((0, 0)))
    fixed: tuple[tuple[str, float], ...] = ()

    def vcov(self, scale="reported", *, allow_weak=False):
        """Return a copy; weak information requires explicit diagnostic access."""
        if self.status not in {"ok", "ok_weak_information"}:
            raise ValueError(f"No reliable covariance: {self.status}")
        if self.status == "ok_weak_information" and not allow_weak:
            raise ValueError("Weak information: inspect diagnostics; use allow_weak=True for diagnostic access")
        matrices = {"estimated": self.estimated_covariance,
                    "reported": self.reported_covariance,
                    "derived": self.derived_covariance}
        if scale not in matrices:
            raise ValueError("scale must be estimated, reported or derived")
        return matrices[scale].copy()

    def coef_table(self, alpha=0.05):
        """Parameters, delta SE and intervals; no zero-null tests for scales.

        Positive coordinates use transformed normal intervals in their fitted
        coordinates. Spline square intervals include zero when the root interval
        crosses zero. Derived proportions use logit-delta intervals.
        """
        if not 0 < alpha < 1:
            raise ValueError("alpha must be between zero and one")
        columns = ["parameter", "kind", "estimate", "SE", "z", "p", "lower", "upper", "interval"]
        metadata = ["SE_method", "parameter_warnings", "inference_status", "inference_warnings"]
        if self.status not in {"ok", "ok_weak_information"}:
            return pd.DataFrame(columns=columns+metadata)
        q = float(norm.ppf(1-alpha/2))
        se = np.sqrt(np.diag(self.reported_covariance))
        raw_se = np.sqrt(np.diag(self.estimated_covariance))
        rows, methods, row_warnings = [], [], []
        for i, name in enumerate(self.names):
            value, uncertainty = float(self.estimates[i]), float(se[i])
            lo, hi = self.raw_values[i] + np.array([-q, q])*raw_se[i]
            mode = self.transforms[i]
            warning = ""
            interval = "normal" if mode == "identity" else "transformed_normal"
            if mode == "exp":
                with np.errstate(over="ignore"):
                    lo, hi = np.exp([lo, hi])
                if self.estimated_covariance[i, i] > 1.:
                    warning = "large_log_coordinate_uncertainty"
                    interval = "uninformative"
            elif mode == "square":
                if lo <= 0 <= hi:
                    warning = "near_zero_spline_increment"
                    interval = "transformed_normal_includes_zero"
                lo, hi = (0. if lo <= 0 <= hi else min(lo*lo, hi*hi)), max(lo*lo, hi*hi)
            testable = mode == "identity" and name.startswith(("latent|", "membership|"))
            z = value/uncertainty if testable and uncertainty > 0 else np.nan
            rows.append([name, "free", value, uncertainty, z,
                         float(2*norm.sf(abs(z))) if np.isfinite(z) else np.nan,
                         float(lo), float(hi), interval])
            methods.append("identity_normal" if mode == "identity" else "delta_reported_scale")
            row_warnings.append(warning)
        for name, value in self.fixed:
            rows.append([name, "fixed", value, np.nan, np.nan, np.nan, np.nan, np.nan, "not_applicable"])
            methods.append("not_applicable"); row_warnings.append("")
        for i, name in enumerate(self.derived_names):
            value = float(self.derived_values[i])
            uncertainty = float(np.sqrt(self.derived_covariance[i, i]))
            if 0 < value < 1 and uncertainty > 0:
                center = math.log(value/(1-value))
                width = q*uncertainty/(value*(1-value))
                from scipy.special import expit
                lo, hi = expit([center-width, center+width])
                rows.append([name, "derived", value, uncertainty, np.nan, np.nan,
                             float(lo), float(hi), "logit_delta"])
                methods.append("delta_reported_scale"); row_warnings.append("")
            else:
                rows.append([name, "fixed", value, np.nan, np.nan, np.nan, np.nan, np.nan, "not_applicable"])
                methods.append("not_applicable"); row_warnings.append("")
        table = pd.DataFrame(rows, columns=columns)
        table["SE_method"] = methods
        table["parameter_warnings"] = row_warnings
        # CSV exports must retain the same qualification as the result object.
        table["inference_status"] = self.status
        table["inference_warnings"] = "; ".join(self.diagnostics.get("warnings", []))
        return table

    def to_json(self):
        """A JSON-safe dictionary; no individual records or posterior output."""
        def clean(x):
            if isinstance(x, dict): return {k: clean(v) for k, v in x.items()}
            if isinstance(x, (list, tuple)): return [clean(v) for v in x]
            if isinstance(x, np.ndarray): return clean(x.tolist())
            if isinstance(x, (float, np.floating)): return float(x) if np.isfinite(x) else None
            if isinstance(x, np.integer): return int(x)
            return x
        return clean({"status": self.status, "diagnostics": self.diagnostics,
                      "coefficients": self.coef_table().to_dict("records"),
                      "estimated_names": self.estimated_names, "estimated_values": self.raw_values,
                      "reported_names": self.names, "coordinate_transforms": self.transforms,
                      "estimated_covariance": self.estimated_covariance,
                      "reported_covariance": self.reported_covariance,
                      "derived_names": self.derived_names, "derived_covariance": self.derived_covariance})


class _FreeSpec:
    """Identified coordinates generated from the actual saved model structure."""

    def __init__(self, model):
        self.base = {n: p.detach().clone() for n, p in model.named_parameters()}
        self.slots, self.names, self.transforms, self.raw_names = [], [], [], []
        pieces = []
        for name, param in model.named_parameters():
            mask = torch.full(param.shape, param.requires_grad, dtype=torch.bool, device=param.device)
            if name == "pi_logits": mask[-1] = False
            if name == "beta": mask[0, 0] = False
            if name == "chol_D": mask[:] = False  # only q=1 is admitted
            indices = mask.reshape(-1).nonzero().reshape(-1)
            offset = len(self.names)
            for index in indices.detach().cpu().tolist():
                transform = "identity"
                if name == "pi_logits":
                    label = f"membership|class{index+1}_vs_class{model.K}|logit"
                elif name == "beta":
                    cls, degree = divmod(index, model.p)
                    label = f"latent|class{cls+1}|" + ("intercept" if degree == 0 else f"time_scaled^{degree}")
                elif name == "log_sigma":
                    label, transform = f"marker{index+1}|residual_SD_latent", "exp"
                elif name.startswith("link_fns."):
                    _, marker, kind = name.split(".", 2)
                    prefix = f"marker{int(marker)+1}|{model.link_names[int(marker)]}|"
                    if kind == "log_scale": label, transform = prefix+"scale", "exp"
                    elif kind == "log_beta4": label, transform = prefix+"beta4", "exp"
                    elif kind == "raw_coef":
                        label = prefix+("intercept" if index == 0 else f"coefficient{index}")
                        transform = "identity" if index == 0 else "square"
                    else: label = prefix+kind
                else:
                    raise ValueError(f"Unsupported parameter layout: {name}")
                self.names.append(label)
                self.raw_names.append(f'{name}[{index}]')
                self.transforms.append(transform)
            if indices.numel():
                self.slots.append((name, indices, offset, indices.numel()))
                pieces.append(param.detach().reshape(-1)[indices])
        self.point = torch.cat(pieces)
        if len(set(self.names)) != len(self.names):
            raise ValueError("Parameter names are not unique")

    def parameters(self, point):
        result = dict(self.base)
        for name, index, offset, count in self.slots:
            result[name] = self.base[name].reshape(-1).scatter(
                0, index, point[offset:offset+count]).reshape(self.base[name].shape)
        return result

    def reported(self, point):
        return torch.stack([torch.exp(v) if mode == "exp" else v*v if mode == "square" else v
                            for v, mode in zip(point, self.transforms)])


def _covariance(information):
    """Solve the original information after a positive diagonal congruence."""
    h = (information+information.T)/2
    if not np.isfinite(h).all(): return "nonfinite_information", None, {}
    diagonal = np.abs(np.diag(h))
    scale = np.ones_like(diagonal)
    np.divide(1., np.sqrt(diagonal), out=scale, where=diagonal > 0)
    normalized = scale[:, None]*h*scale[None, :]
    normalized = (normalized+normalized.T)/2
    eigen = np.linalg.eigvalsh(normalized)
    threshold = max(1e-10, float(eigen[-1])*1e-12)
    diagnostic = dict(normalized_min_eigenvalue=float(eigen[0]),
                      normalized_max_eigenvalue=float(eigen[-1]), information_threshold=threshold,
                      normalization="positive_diagonal_congruence", ridge=0., damping=0.)
    if eigen[0] <= 0: return "not_positive_definite", None, diagnostic
    diagnostic['normalized_condition_number'] = float(eigen[-1]/eigen[0])
    if eigen[0] <= threshold: return "ill_conditioned", None, diagnostic
    inverse = _symmetric_solve(normalized, np.eye(len(h)), assume_a='sym',
                               check_finite=False)
    inverse = (inverse+inverse.T)/2
    covariance = scale[:, None]*inverse*scale[None, :]
    covariance = (covariance+covariance.T)/2
    if not np.isfinite(covariance).all() or np.any(np.diag(covariance) <= 0):
        return "nonfinite_information", None, diagnostic
    # Certify the covariance actually returned, including rounding during
    # symmetrization and the transformation back to the fitting coordinates.
    returned_inverse = covariance/scale[:, None]/scale[None, :]
    residual = np.linalg.norm(normalized@returned_inverse-np.eye(len(h)), ord=np.inf)
    diagnostic.update(normalized_solve_residual=float(residual),
                      information_solver='symmetric_pivoted')
    if not np.isfinite(residual) or residual > 1e-6:
        return "ill_conditioned", None, diagnostic
    return "ok", covariance, diagnostic


def _information_qualifications(certificate, transforms, covariance, names):
    """Conservative interface flags, not tests of statistical identifiability.

    Log-coordinate uncertainty is dimensionless. A variance cutoff is not
    applied to squared spline roots: their units depend on the marker scale.
    """
    condition_limit, log_variance_limit = 1e8, 1.
    warnings = []
    if certificate['normalized_condition_number'] > condition_limit:
        warnings.append('weak_information: inspect parameter uncertainty and numerical sensitivity')
    affected = [name for name, mode, variance in zip(names, transforms, np.diag(covariance))
                if mode == 'exp' and variance > log_variance_limit]
    if affected:
        warnings.append('large_log_coordinate_uncertainty: local normal intervals may be uninformative')
    return dict(warnings=warnings, weak_log_parameters=affected,
                weak_information_condition_limit=condition_limit,
                log_coordinate_variance_warning_limit=log_variance_limit)


def infer(result, data, *, subject, device="cpu", chunk_units=None,
          work_limit=20_000_000, max_parameters=64, timeout_sec=None,
          progress: Callable[[dict], None] | None = None) -> MultInference:
    """Compute model-based SE without updating a fit.

    Supports K>=1, M>=2, shared random intercept, linear/beta/I-spline links.
    Inputs must be exactly the model's fitted input, including any preprocessing.
    Time coefficients refer to the saved scaled time; latent residual SD is on
    the common latent scale. Subsets and changed units are not interchangeable.
    A failed result contains diagnostics, never a regularized substitute SE.
    ``progress`` is called before/after whole-subject blocks for durable logging.
    ``timeout_sec`` is cooperative; use a supervisor to enforce hard limits.
    """
    started = time.perf_counter()
    diagnostic = {"method": "observed_information_delta", "dtype": "float64", "device": device,
                  "model_selection_uncertainty_included": False, "optimizer_calls": 0,
                  "completed_batches": 0, "work_limit": work_limit, "warnings": []}

    def finish(status, **values):
        diagnostic['elapsed_sec'] = time.perf_counter()-started
        return MultInference(status, dict(diagnostic), **values)

    if device not in ("cpu", "cuda"):
        raise ValueError("device must be cpu or cuda")
    if chunk_units is not None and (isinstance(chunk_units, bool) or not isinstance(chunk_units, Integral) or chunk_units < 1):
        raise ValueError("chunk_units must be a positive integer")
    for name, value in (("work_limit", work_limit), ("max_parameters", max_parameters)):
        if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    if timeout_sec is not None and (isinstance(timeout_sec, bool) or not isinstance(timeout_sec, Real)
                                    or not math.isfinite(timeout_sec) or timeout_sec <= 0):
        raise ValueError("timeout_sec must be finite and positive, or None")
    if getattr(result, '_model_kind', None) != 'multlcmm':
        return finish('unsupported_model')
    if result.conv != 1: return finish('not_converged')
    config = getattr(result, '_model_config', {})
    if (config.get('q') != 1 or config.get('M', 0) < 2 or
            any(x not in {'linear', 'beta', 'splines'} for x in config.get('link_names', []))):
        return finish('unsupported_model')
    if (not np.all(np.asarray(result._y_means) == 0) or not np.all(np.asarray(result._y_stds) == 1)):
        diagnostic['reason'] = 'Legacy internal outcome standardization is not supported'
        return finish('unsupported_model')
    if device == 'cuda' and not torch.cuda.is_available():
        diagnostic['reason'] = 'CUDA unavailable; inference does not silently change device'
        return finish('unsupported_model')
    from ._multlcmm import _prepare_multivariate
    model = restore_model(result, device, torch.float64)
    spec = _FreeSpec(model)
    if len(spec.names) != result.npm:
        diagnostic['reason'] = 'Identified dimension does not match npm'
        return finish('unsupported_model')
    if len(spec.names) > max_parameters:
        diagnostic['reason'] = 'Free parameter resource limit exceeded'
        return finish('resource_aborted')
    tensors = _prepare_multivariate(data, result.fixed_formula, subject, result.random_formula,
                                   torch.device(device), time_scale=result._time_scale,
                                   tensor_dtype=torch.float64, standardize_y=False)
    diagnostic.update(K=result.ng, N=tensors['N'], L=tensors['N_obs'], M=tensors['M'],
                      free_parameters=len(spec.names), time_scale=float(result._time_scale),
                      parameter_names=spec.names, links=model.link_names)
    if (tensors['N'] != result.n_subjects or tensors['N_obs'] != result.n_obs or
            not np.array_equal(tensors['subjects'], result.subject_ids)):
        diagnostic['reason'] = 'Input dimensions or unit identities differ from the fitted input'
        return finish('objective_mismatch')
    guards = model.numerical_guard_reasons()
    for link in model.link_fns:
        if hasattr(link, 'numerical_guard_reasons'): guards += link.numerical_guard_reasons()
        if hasattr(link, 'raw_coef') and bool((link.raw_coef[1:] == 0).any()):
            guards.append('spline_coefficient_boundary')
    if guards:
        diagnostic['guards'] = guards
        return finish('numeric_guard_boundary')
    # Link derivative floors are not statistical constraints; refuse a fit
    # evaluated on a clamped spline density instead of silently reporting Wald SE.
    for m, link in enumerate(model.link_fns):
        if model.link_names[m] == 'splines':
            _, basis = link._basis_tensors(tensors['Y'][:, m])
            _, coef = link._coef()
            if bool((basis@coef[:basis.shape[1]] <= 1e-12).any()):
                diagnostic['guards'] = ['spline_density_floor']
                return finish('numeric_guard_boundary')
    call = tuple(tensors[k] for k in ('X', 'Z', 'Y', 'subject_idx', 'N'))
    counts = torch.bincount(tensors['subject_idx'], minlength=tensors['N']).cpu().tolist()
    row_limit = max(1, work_limit//(tensors['M']*len(spec.names)**2))
    if max(counts) > row_limit:
        diagnostic['reason'] = 'A complete unit exceeds the requested batch work limit'
        return finish('resource_aborted')
    batches, first, count, units = [], 0, 0, 0
    for i, n in enumerate(counts):
        if units and (count+n > row_limit or (chunk_units is not None and units >= chunk_units)):
            batches.append((first, first+count, i-units, i))
            first, count, units = first+count, 0, 0
        count, units = count+n, units+1
    batches.append((first, first+count, len(counts)-units, len(counts)))
    diagnostic['total_batches'] = len(batches)
    point = spec.point.detach().requires_grad_(True)
    h = np.zeros((len(point), len(point))); g = np.zeros(len(point)); loss = 0.
    buffers = {k: v.detach().clone() for k, v in model.named_buffers()}
    try:
        for ordinal, (a, b, first_unit, last_unit) in enumerate(batches, 1):
            if timeout_sec is not None and time.perf_counter()-started > timeout_sec:
                return finish('resource_aborted')
            if progress: progress(dict(event='batch_begin', ordinal=ordinal, total=len(batches)))
            batch = (call[0][a:b], call[1][a:b], call[2][a:b], call[3][a:b]-first_unit, last_unit-first_unit)
            def objective(values):
                return torch.func.functional_call(model, (spec.parameters(values), buffers), batch)
            value = objective(point)
            gradient = torch.autograd.grad(value, point)[0]
            information = torch.autograd.functional.hessian(objective, point)
            loss += float(value.detach().cpu())
            g += gradient.detach().cpu().numpy()
            h += information.detach().cpu().numpy()
            diagnostic['completed_batches'] = ordinal
            if progress: progress(dict(event='batch_completed', ordinal=ordinal, total=len(batches)))
        if timeout_sec is not None and time.perf_counter()-started > timeout_sec:
            return finish('resource_aborted')
        diagnostic.update(recomputed_loglik=-loss, saved_loglik=float(result.loglik),
                          loglik_absolute_difference=abs(-loss-result.loglik),
                          max_abs_total_score=float(np.max(np.abs(g))))
        if not np.isfinite(loss) or abs(-loss-result.loglik) > 1e-8+1e-12*max(1., abs(result.loglik)):
            return finish('objective_mismatch')
        if not np.isfinite(g).all() or np.max(np.abs(g)) > 1e-4:
            return finish('not_stationary')
        status, covariance, certificate = _covariance(h)
        diagnostic.update(certificate)
        if status != 'ok': return finish(status)
        diagnostic.update(_information_qualifications(certificate, spec.transforms, covariance, spec.names))
        diagnostic['newton_decrement_squared'] = float(g@covariance@g)
        jacobian = torch.autograd.functional.jacobian(spec.reported, point).detach().cpu().numpy()
        reported = spec.reported(point).detach().cpu().numpy()
        rep_cov = jacobian@covariance@jacobian.T
        def proportions(values):
            logits = spec.parameters(values)['pi_logits'].clone()
            logits[-1] = 0.
            return torch.softmax(logits, dim=0)
        probs = proportions(point).detach().cpu().numpy()
        jpi = torch.autograd.functional.jacobian(proportions, point).detach().cpu().numpy()
        pi_cov = jpi@covariance@jpi.T
        if not all(np.isfinite(x).all() for x in (reported, rep_cov, probs, pi_cov)):
            return finish('nonfinite_information')
        fixed = ((f'membership|class{model.K}_reference|logit', 0.),
                 ('latent|class1|intercept', 0.), ('random|intercept_variance_latent', 1.))
        inference_status = 'ok_weak_information' if diagnostic['warnings'] else 'ok'
        return finish(inference_status, names=tuple(spec.names), estimated_names=tuple(spec.raw_names), transforms=tuple(spec.transforms),
                      raw_values=point.detach().cpu().numpy().copy(), estimates=reported,
                      information=(h+h.T)/2, estimated_covariance=covariance,
                      reported_covariance=(rep_cov+rep_cov.T)/2,
                      derived_names=tuple(f'membership|class{k+1}|proportion' for k in range(model.K)),
                      derived_values=probs, derived_covariance=(pi_cov+pi_cov.T)/2, fixed=fixed)
    except (MemoryError, torch.OutOfMemoryError) as exc:
        diagnostic['error'] = str(exc)
        return finish('resource_aborted')
    except (FloatingPointError, np.linalg.LinAlgError) as exc:
        diagnostic['error'] = str(exc)
        return finish('nonfinite_information')
