"""Common-latent-process multivariate LCMM.

This module implements supported multivariate outcomes sharing one latent
process; it is not an aggregation of independent ``hlme`` fits.
"""

from __future__ import annotations

import math
import numbers
import re
from copy import deepcopy
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from ._fit import _score_diagnostics, _covariance_original, _record_candidate
from ._spec import polynomial_terms, validate_formula, validate_fit_controls
from ._link import make_link, BetaLink
from ._starts import posterior_trajectory_geometry, apply_posterior_trajectory_split
from ._result import FastLCMMResult
from ._selection import (CandidateBank, FitDiagnosticsMixin, FitError,
                         posterior_diagnostics, validate_selection_controls, warn_fit)

LOG2PI = math.log(2.0 * math.pi)


def _resolve_torch_dtype(dtype: str | torch.dtype,
                         start_strategies: Optional[list[str] | tuple[str, ...]] = None) -> torch.dtype:
    if isinstance(dtype, torch.dtype):
        return dtype
    key = str(dtype).lower()
    if key == "auto":
        strategies = start_strategies or []
        if any(
            (strategy or "").lower().startswith(("lcmm_gridsearch_like", "random_minit_full_vector"))
            for strategy in strategies
        ):
            return torch.float64
        return torch.float32
    if key in {"float64", "double", "torch.float64", "torch.double"}:
        return torch.float64
    if key in {"float32", "single", "torch.float32", "torch.single"}:
        return torch.float32
    raise ValueError("dtype must be 'auto', 'float32', or 'float64'")


def _valid_loglik(value: float) -> bool:
    # Total likelihood grows with observation count and measurement units.
    # Its magnitude alone is not a numerical validity criterion.
    return math.isfinite(float(value))


def _scatter_sum(values: torch.Tensor, index: torch.Tensor, size: int) -> torch.Tensor:
    out = torch.zeros(size, dtype=values.dtype, device=values.device)
    return out.scatter_add(0, index, values)


def _parse_multivariate_formula(fixed: str) -> tuple[list[str], str]:
    lhs, rhs = fixed.split("~", 1)
    outcomes = [x.strip() for x in lhs.split("+") if x.strip()]
    if len(outcomes) < 2:
        raise ValueError("multlcmm requires at least two outcomes on the left side")
    return outcomes, rhs.strip()


def _infer_time_col(rhs: str, data: pd.DataFrame, outcomes: list[str]) -> str:
    m = re.search(r"poly\s*\(\s*(\w+)", rhs)
    if m:
        return m.group(1)
    for col in sorted(data.columns, key=len, reverse=True):
        if col in rhs and col not in outcomes:
            return col
    for name in ["time", "Time", "TIME", "age", "t", "hour", "visit"]:
        if name in data.columns:
            return name
    raise ValueError(f"Cannot infer time column from formula: {rhs}")


def _prepare_multivariate(data: pd.DataFrame,
                          fixed: str,
                          subject: str,
                          random: str,
                          device: torch.device,
                          y_means=None,
                          y_stds=None,
                          time_scale=None,
                          tensor_dtype: torch.dtype = torch.float32,
                          standardize_y: bool = True) -> dict:
    outcomes, rhs = _parse_multivariate_formula(fixed)
    _, time_col, degree, random_slope = validate_formula(fixed, None, random, data, 1)

    df = (
        data.dropna(subset=[subject, time_col] + outcomes)
        .sort_values([subject, time_col])
        .reset_index(drop=True)
    )
    if df.empty:
        raise ValueError("No complete multivariate observations remain")
    if not np.isfinite(df[[time_col] + outcomes].to_numpy(dtype=float)).all():
        raise ValueError("Time and outcomes must be finite numeric values")
    subjects = df[subject].unique()
    subj_map = {s: i for i, s in enumerate(subjects)}
    sidx = df[subject].map(subj_map).to_numpy(np.int64)

    t_raw = df[time_col].to_numpy(np.float64)
    if time_scale is None:
        time_scale = float(t_raw.max()) if t_raw.max() > 0 else 1.0
    t = t_raw / float(time_scale)

    y_raw = df[outcomes].to_numpy(np.float64)
    if standardize_y:
        if y_means is None:
            y_means = y_raw.mean(axis=0)
        if y_stds is None:
            y_stds = y_raw.std(axis=0)
            y_stds = np.where(y_stds < 1e-10, 1.0, y_stds)
        y = (y_raw - y_means) / y_stds
    else:
        if y_means is None:
            y_means = np.zeros(y_raw.shape[1], dtype=np.float64)
        if y_stds is None:
            y_stds = np.ones(y_raw.shape[1], dtype=np.float64)
        y = y_raw

    X = np.column_stack([np.ones(len(df))] + [t ** d for d in range(1, degree + 1)])
    Z = np.column_stack([np.ones(len(df))] + ([t] if random_slope else []))

    def tt(a, dtype=None):
        if dtype is None:
            dtype = tensor_dtype
        return torch.tensor(a, dtype=dtype, device=device)

    return {
        "X": tt(X),
        "Z": tt(Z),
        "Y": tt(y),
        "Y_raw": tt(y_raw),
        "time_obs": tt(t),
        "subject_idx": tt(sidx, dtype=torch.long),
        "N": len(subjects),
        "N_obs": len(df),
        "M": len(outcomes),
        "subjects": subjects,
        "outcomes": outcomes,
        "time_col": time_col,
        "degree": degree,
        "random_slope": random_slope,
        "y_means": np.asarray(y_means, dtype=np.float64),
        "y_stds": np.asarray(y_stds, dtype=np.float64),
        "time_scale": float(time_scale),
        "n_fixed": X.shape[1],
        "n_random": Z.shape[1],
    }


class CommonLatentProcessLCMM(nn.Module):
    """Continuous multivariate LCMM with one shared latent process."""

    def __init__(self,
                 K: int,
                 p: int,
                 q: int,
                 M: int,
                 link_names: Optional[list[str]] = None,
                 link_kwargs: Optional[list[dict]] = None,
                 gh_nodes: int = 20):
        super().__init__()
        self.K = K
        self.p = p
        self.q = q
        self.M = M
        self.link_names = [x.lower() for x in (link_names or ["linear"] * M)]
        self.gh_nodes = int(gh_nodes)
        if len(self.link_names) != M:
            raise ValueError("link must have one entry per outcome")
        link_kwargs = link_kwargs or [{} for _ in range(M)]
        self.link_fns = nn.ModuleList([
            make_link(name, **kwargs) for name, kwargs in zip(self.link_names, link_kwargs)
        ])
        self.pi_logits = nn.Parameter(torch.zeros(K))
        self.beta = nn.Parameter(torch.zeros(K, p))
        self.use_marker_measurement_params = any(name == "identity" for name in self.link_names)
        if M > 1 and self.use_marker_measurement_params:
            self.outcome_intercepts = nn.Parameter(torch.zeros(M - 1))
            self.outcome_loadings_raw = nn.Parameter(torch.zeros(M - 1))
        else:
            self.register_parameter("outcome_intercepts", None)
            self.register_parameter("outcome_loadings_raw", None)
        self.log_sigma = nn.Parameter(torch.zeros(M))
        n_chol = q * (q + 1) // 2
        self.chol_D = nn.Parameter(torch.zeros(n_chol))

    @property
    def has_non_linear_links(self) -> bool:
        return any(name != "linear" for name in self.link_names)

    @property
    def has_threshold_links(self) -> bool:
        return any(name == "thresholds" for name in self.link_names)

    @property
    def link_n_params(self) -> int:
        return sum(link.n_params for link in self.link_fns)

    def fit_links(self, y_raw: np.ndarray):
        for m, name in enumerate(self.link_names):
            marker = y_raw[:, m]
            if name in {"linear", "beta"} and hasattr(self.link_fns[m], "fit_range"):
                self.link_fns[m].fit_range(marker)
            elif name == "splines" and hasattr(self.link_fns[m], "fit_knots"):
                self.link_fns[m].fit_knots(marker)

    def _loadings(self) -> torch.Tensor:
        if self.M == 1 or self.outcome_loadings_raw is None:
            return torch.ones(self.M, device=self.beta.device, dtype=self.beta.dtype)
        rest = torch.nn.functional.softplus(self.outcome_loadings_raw) + 1e-4
        return torch.cat([torch.ones(1, device=rest.device, dtype=rest.dtype), rest])

    def _intercepts(self) -> torch.Tensor:
        if self.M == 1 or self.outcome_intercepts is None:
            return torch.zeros(self.M, device=self.beta.device, dtype=self.beta.dtype)
        return torch.cat([
            torch.zeros(1, device=self.beta.device, dtype=self.beta.dtype),
            self.outcome_intercepts,
        ])

    def _D(self) -> torch.Tensor:
        if self.q == 1:
            return torch.ones((1, 1), dtype=self.chol_D.dtype, device=self.chol_D.device)
        # Identify the common latent scale for random-slope models too.
        l00 = torch.ones((), dtype=self.chol_D.dtype, device=self.chol_D.device)
        l10 = self.chol_D[1].clamp(-20, 20)
        l11 = torch.exp(self.chol_D[2].clamp(-8, 8))
        return torch.stack([
            torch.stack([l00 ** 2, l00 * l10]),
            torch.stack([l00 * l10, l10 ** 2 + l11 ** 2]),
        ])

    def numerical_guard_reasons(self):
        reasons = []
        with torch.no_grad():
            if bool((self.log_sigma.abs() >= 8).any()): reasons.append('residual_scale_guard')
            if self.q == 2:
                if bool(self.chol_D[1].abs() >= 20): reasons.append('random_covariance_guard')
                if bool(self.chol_D[2].abs() >= 8): reasons.append('random_scale_guard')
            if self.K > 1 and bool((self._class_probs() <= 1e-10).any()):
                reasons.append('class_prior_floor')
            # Covariance and measurement parameters are shared across classes.
            # Equal effective beta rows therefore give identical densities:
            # their prior weights cannot be identified separately. Use exact
            # equality only; proximity is assessed by the information check.
            if self.K > 1 and torch.unique(self._latent_beta(), dim=0).shape[0] < self.K:
                reasons.append('identical_mixture_components')
        return reasons

    def _latent_beta(self) -> torch.Tensor:
        """Return latent-process fixed effects with R multlcmm constraints.

        R ``multlcmm`` identifies the common latent-process scale by fixing the
        first class latent intercept to zero. The marker link intercepts absorb
        the location shift. Keeping beta[0, 0] free duplicates that location and
        makes R-parameter likelihood audits depend on a non-identifiable shift.
        """
        beta = self.beta.clone()
        beta[0, 0] = 0.0
        return beta

    def _subject_ll(self, X, Z, Y, subject_idx, N: int, k: int) -> torch.Tensor:
        alpha = self._intercepts()
        gamma = self._loadings()
        sigma2 = torch.exp(self.log_sigma.clamp(-8, 8)) ** 2
        D = self._D()
        out = []
        for i in range(N):
            mask = subject_idx == i
            Xi = X[mask]
            Zi = Z[mask]
            Yi = Y[mask]
            ni = Yi.shape[0]
            latent_mean = Xi @ self.beta[k]
            mean = alpha.unsqueeze(0) + latent_mean.unsqueeze(1) * gamma.unsqueeze(0)
            resid = (Yi - mean).reshape(-1)

            G = (Zi[:, None, :] * gamma[None, :, None]).reshape(ni * self.M, self.q)
            V = G @ D @ G.T
            diag = sigma2.repeat(ni)
            V = V + torch.diag(diag) + 1e-6 * torch.eye(
                ni * self.M, dtype=Y.dtype, device=Y.device
            )
            try:
                L = torch.linalg.cholesky(V)
                sol = torch.cholesky_solve(resid[:, None], L).squeeze(1)
                logdet = 2.0 * torch.log(torch.diagonal(L)).sum()
            except Exception:
                Vinv = torch.linalg.pinv(V)
                sol = Vinv @ resid
                sign, logdet = torch.linalg.slogdet(V)
                if sign <= 0:
                    logdet = torch.logdet(V + 1e-4 * torch.eye(V.shape[0], device=V.device))
            quad = torch.dot(resid, sol)
            out.append(-0.5 * (resid.numel() * LOG2PI + logdet + quad))
        return torch.stack(out)

    def _transform_continuous_links(self, Y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        gy_cols = []
        lj_cols = []
        for m, link_fn in enumerate(self.link_fns):
            y_m = Y[:, m]
            gy_cols.append(link_fn(y_m))
            lj_cols.append(link_fn.log_jacobian(y_m))
        return torch.stack(gy_cols, dim=1), torch.stack(lj_cols, dim=1)

    def _continuous_link_inputs(self, Y, subject_idx, N):
        gy, log_jac = self._transform_continuous_links(Y)
        return gy, _scatter_sum(log_jac.sum(dim=1), subject_idx, N)

    def _subject_ll_continuous_links(self, X, Z, Y, subject_idx, N: int, k: int,
                                     prepared=None) -> torch.Tensor:
        gy, sum_lj = prepared if prepared is not None else self._continuous_link_inputs(Y, subject_idx, N)
        ll = self._subject_ll_common_latent_gaussian(X, Z, gy, subject_idx, N, k)
        return ll + sum_lj

    def _subject_ll_common_latent_gaussian(self, X, Z, GY, subject_idx, N: int, k: int) -> torch.Tensor:
        """Gaussian marker likelihood on the common latent-process scale.

        R ``multlcmm`` first maps each marker through its link function, then
        models the transformed marker as the common latent process plus
        marker-specific residual error. Without explicit ``contrast()`` terms,
        there is no extra marker intercept or loading in the mean.
        """
        sigma2 = torch.exp(self.log_sigma.clamp(-8, 8)) ** 2
        if self.q == 1:
            latent_mean = X @ self._latent_beta()[k]
            resid = GY - latent_mean.unsqueeze(1)
            inv_sigma2 = 1.0 / sigma2
            log_sigma2_sum = torch.log(sigma2).sum()

            # With a shared random intercept, each subject covariance is
            # S_i + d^2 11', where S_i is diagonal with marker-specific
            # residual variances. Matrix determinant lemma and Woodbury reduce
            # the subject likelihood to four scatter sums, avoiding one dense
            # Cholesky factorization per subject per LBFGS closure.
            d2 = torch.ones((), dtype=GY.dtype, device=GY.device)
            n_i = _scatter_sum(torch.ones_like(latent_mean), subject_idx, N)
            sum_inv = _scatter_sum(
                torch.ones_like(latent_mean) * inv_sigma2.sum(), subject_idx, N
            )
            sum_r_inv = _scatter_sum((resid * inv_sigma2).sum(dim=1), subject_idx, N)
            sum_r2_inv = _scatter_sum((resid ** 2 * inv_sigma2).sum(dim=1), subject_idx, N)

            log_det = n_i * log_sigma2_sum + torch.log1p(d2 * sum_inv)
            quad = sum_r2_inv - (d2 * sum_r_inv ** 2) / (1.0 + d2 * sum_inv)
            return -0.5 * (n_i * self.M * LOG2PI + log_det + quad)
        else:
            D = self._D()
        out = []
        for i in range(N):
            mask = subject_idx == i
            Xi = X[mask]
            Zi = Z[mask]
            Yi = GY[mask]
            ni = Yi.shape[0]
            latent_mean = Xi @ self._latent_beta()[k]
            mean = latent_mean.unsqueeze(1).expand(ni, self.M)
            resid = (Yi - mean).reshape(-1)

            G = Zi[:, None, :].expand(ni, self.M, self.q).reshape(ni * self.M, self.q)
            V = G @ D @ G.T
            diag = sigma2.repeat(ni)
            V = V + torch.diag(diag) + 1e-6 * torch.eye(
                ni * self.M, dtype=GY.dtype, device=GY.device
            )
            try:
                L = torch.linalg.cholesky(V)
                sol = torch.cholesky_solve(resid[:, None], L).squeeze(1)
                logdet = 2.0 * torch.log(torch.diagonal(L)).sum()
            except Exception:
                Vinv = torch.linalg.pinv(V)
                sol = Vinv @ resid
                sign, logdet = torch.linalg.slogdet(V)
                if sign <= 0:
                    logdet = torch.logdet(V + 1e-4 * torch.eye(V.shape[0], device=V.device))
            quad = torch.dot(resid, sol)
            out.append(-0.5 * (resid.numel() * LOG2PI + logdet + quad))
        return torch.stack(out)

    def _subject_ll_links(self, X, Y, subject_idx, N: int, k: int) -> torch.Tensor:
        """Subject likelihood for outcome-specific links.

        Conditional on a random intercept, outcomes are independent
        measurements of the shared latent process. Continuous links contribute
        a Gaussian density on g(Y) plus the Jacobian; thresholds links
        contribute ordinal interval probabilities.
        """
        if self.q != 1:
            raise ValueError("multlcmm with non-linear/ordinal links currently supports random='~ 1'")

        sigma = torch.exp(self.log_sigma.clamp(-8, 8)).clamp_min(1e-6)
        d2 = torch.ones((), dtype=Y.dtype, device=Y.device)
        if self.has_threshold_links:
            # R lcmm::multlcmm switches to Monte Carlo / quasi-Monte Carlo
            # integration as soon as a thresholds marker is present. R uses an
            # Owen-scrambled Sobol set; a plain Sobol sequence starts at 0, and
            # qnorm(0) creates an artificial extreme integration point. Use a
            # scrambled Sobol rule so the thresholds path follows the same
            # numerical-integration family without endpoint artifacts. In this
            # path ``gh_nodes`` is interpreted as the number of QMC points.
            n_integ = max(int(self.gh_nodes), 1)
            sobol = torch.quasirandom.SobolEngine(dimension=1, scramble=True, seed=20260619)
            u = sobol.draw(n_integ).squeeze(1).to(dtype=Y.dtype, device=Y.device)
            u = u.clamp(1e-12, 1.0 - 1e-12)
            normal = torch.distributions.Normal(
                torch.zeros((), dtype=Y.dtype, device=Y.device),
                torch.ones((), dtype=Y.dtype, device=Y.device),
            )
            nodes = normal.icdf(u)
            log_weights = torch.full((n_integ,), -math.log(float(n_integ)), dtype=Y.dtype, device=Y.device)
        else:
            nodes_np, weights_np = np.polynomial.hermite.hermgauss(self.gh_nodes)
            nodes = torch.tensor(nodes_np, dtype=Y.dtype, device=Y.device)
            weights = torch.tensor(weights_np, dtype=Y.dtype, device=Y.device)
            log_weights = torch.log(weights.clamp_min(1e-30)) - 0.5 * math.log(math.pi)

        base_latent = X @ self._latent_beta()[k]
        subj_ll = []
        for i in range(N):
            mask = subject_idx == i
            eta0 = base_latent[mask]
            Yi = Y[mask]
            if self.has_threshold_links:
                latent_nodes = eta0.unsqueeze(0) + torch.sqrt(d2) * nodes.unsqueeze(1)
                node_ll = torch.zeros(nodes.numel(), dtype=Y.dtype, device=Y.device)
                for m, (name, link_fn) in enumerate(zip(self.link_names, self.link_fns)):
                    y_m = Yi[:, m]
                    eta = latent_nodes
                    if name == "thresholds":
                        node_ll = node_ll + link_fn.log_prob_ordinal(y_m.unsqueeze(0), eta, sigma[m]).sum(dim=1)
                    else:
                        gy = link_fn(y_m).unsqueeze(0)
                        log_jac = link_fn.log_jacobian(y_m).sum()
                        resid = gy - eta
                        node_ll = node_ll + (
                            -0.5 * (LOG2PI + 2.0 * torch.log(sigma[m]) + (resid / sigma[m]) ** 2)
                        ).sum(dim=1) + log_jac
                ll_i = torch.logsumexp(node_ll + log_weights, dim=0)
                subj_ll.append(ll_i)
            else:
                node_ll = []
                for qidx in range(nodes.numel()):
                    latent = eta0 + math.sqrt(2.0) * torch.sqrt(d2) * nodes[qidx]
                    ll = torch.zeros((), dtype=Y.dtype, device=Y.device)
                    for m, (name, link_fn) in enumerate(zip(self.link_names, self.link_fns)):
                        y_m = Yi[:, m]
                        eta = latent
                        gy = link_fn(y_m)
                        log_jac = link_fn.log_jacobian(y_m)
                        resid = gy - eta
                        ll = ll + (
                            -0.5 * (LOG2PI + 2.0 * torch.log(sigma[m]) + (resid / sigma[m]) ** 2)
                            + log_jac
                        ).sum()
                    node_ll.append(ll + log_weights[qidx])
                subj_ll.append(torch.logsumexp(torch.stack(node_ll), dim=0))
        return torch.stack(subj_ll)

    def _class_probs(self) -> torch.Tensor:
        logits = self.pi_logits.clone()
        logits[-1] = 0.0
        return torch.softmax(logits, dim=0)

    def compute_loglik(self, X, Z, Y, subject_idx, N: int) -> torch.Tensor:
        pi = self._class_probs()
        prepared = (self._continuous_link_inputs(Y, subject_idx, N)
                    if not self.has_threshold_links and (self.has_non_linear_links or self.M > 1)
                    else None)
        ll = []
        for k in range(self.K):
            if self.has_threshold_links:
                ll.append(self._subject_ll_links(X, Y, subject_idx, N, k))
            elif self.has_non_linear_links or self.M > 1:
                ll.append(self._subject_ll_continuous_links(X, Z, Y, subject_idx, N, k, prepared))
            else:
                ll.append(self._subject_ll(X, Z, Y, subject_idx, N, k))
        mat = torch.stack(ll, dim=1)
        return torch.logsumexp(mat + torch.log(pi.clamp_min(1e-10)).unsqueeze(0), dim=1).sum()

    @torch.no_grad()
    def posterior_probs(self, X, Z, Y, subject_idx, N: int) -> torch.Tensor:
        pi = self._class_probs()
        prepared = (self._continuous_link_inputs(Y, subject_idx, N)
                    if not self.has_threshold_links and (self.has_non_linear_links or self.M > 1)
                    else None)
        ll = []
        for k in range(self.K):
            if self.has_threshold_links:
                ll.append(self._subject_ll_links(X, Y, subject_idx, N, k))
            elif self.has_non_linear_links or self.M > 1:
                ll.append(self._subject_ll_continuous_links(X, Z, Y, subject_idx, N, k, prepared))
            else:
                ll.append(self._subject_ll(X, Z, Y, subject_idx, N, k))
        mat = torch.stack(ll, dim=1)
        joint = mat + torch.log(pi.clamp_min(1e-10)).unsqueeze(0)
        return torch.exp(joint - torch.logsumexp(joint, dim=1, keepdim=True))

    def forward(self, X, Z, Y, subject_idx, N: int):
        return -self.compute_loglik(X, Z, Y, subject_idx, N)


@dataclass
class FastMultLCMMResult(FitDiagnosticsMixin):
    ng: int
    outcomes: list[str]
    loglik: float
    BIC: float
    AIC: float
    npm: int
    conv: int
    niter: int
    latent_fixef: np.ndarray
    outcome_intercepts: np.ndarray
    outcome_loadings: np.ndarray
    stderr: np.ndarray
    link_params: list[dict]
    ranef_var: np.ndarray
    proportions: np.ndarray
    pprob: pd.DataFrame
    assigned_class: np.ndarray
    subject_ids: np.ndarray
    avg_postprob: float
    rep_logliks: list[float] = field(default_factory=list)
    rep_diagnostics: list[dict] = field(default_factory=list)
    n_subjects: int = 0
    n_obs: int = 0
    fixed_formula: str = ""
    random_formula: str = ""
    optimizer_strategy: str = ""
    start_strategy: str = ""
    optimization_notes: dict = field(default_factory=dict)
    fit_diagnostics: dict = field(default_factory=dict)
    random_start_mean: np.ndarray = field(default_factory=lambda: np.array([]))
    random_start_covariance: np.ndarray = field(default_factory=lambda: np.empty((0, 0)))
    random_start_names: list[str] = field(default_factory=list)
    _y_means: np.ndarray = field(default_factory=lambda: np.array([]))
    _y_stds: np.ndarray = field(default_factory=lambda: np.array([]))
    _time_scale: float = 1.0
    _loglik_scaled: float = np.nan
    _model_kind: str = ""
    _model_config: dict = field(default_factory=dict)
    _model_state: dict = field(default_factory=dict)
    _loglik_scale: str = ""
    _degree: int = 1
    mixture_formula: str = ""

    def summary(self):
        print("=" * 64)
        print("  Multivariate LCMM (common latent process, fast_lcmm)")
        print("=" * 64)
        print(f"  Outcomes         : {', '.join(self.outcomes)}")
        print(f"  Classes (ng)     : {self.ng}")
        print(f"  Subjects         : {self.n_subjects}")
        print(f"  Observations     : {self.n_obs}")
        print(f"  Parameters       : {self.npm}")
        print(f"  Convergence code : {self.conv}")
        print(f"  Fit status       : {self.fit_status}")
        if self.fit_warnings:
            print(f"  Fit warnings     : {', '.join(self.fit_warnings)}")
        if "class_support_satisfied" in self.optimization_notes:
            print(f"  Class support    : {self.optimization_notes['class_support_satisfied']} "
                  f"(minimum posterior proportion >= {self.optimization_notes['min_class_prop_guard']})")
        print(f"  loglik / BIC     : {self.loglik:.4f} / {self.BIC:.4f}")
        print("  Outcome measurement model:")
        for name, a, g, s in zip(self.outcomes, self.outcome_intercepts, self.outcome_loadings, self.stderr):
            print(f"    {name}: intercept={a:.4f}, loading={g:.4f}, sigma={s:.4f}")
        print("=" * 64)


def _init_random(model: CommonLatentProcessLCMM):
    with torch.no_grad():
        model.beta.copy_(
            0.25 * torch.randn(model.beta.shape, dtype=torch.float64, device="cpu").to(
                dtype=model.beta.dtype, device=model.beta.device)
        )
        model.pi_logits.copy_(
            0.25 * torch.randn(model.pi_logits.shape, dtype=torch.float64, device="cpu").to(
                dtype=model.pi_logits.dtype, device=model.pi_logits.device)
        )
        nn.init.constant_(model.log_sigma, -0.3)
        nn.init.constant_(model.chol_D, -0.5)
        if model.M > 1 and model.outcome_intercepts is not None:
            model.outcome_intercepts.copy_(
                0.1 * torch.randn(
                    model.outcome_intercepts.shape, dtype=torch.float64, device="cpu"
                ).to(
                    dtype=model.outcome_intercepts.dtype,
                    device=model.outcome_intercepts.device,
                )
            )
            nn.init.constant_(model.outcome_loadings_raw, 0.5)


def _copy_link_params(model: CommonLatentProcessLCMM, prev: FastMultLCMMResult):
    prev_link_params = getattr(prev, "link_params", None) or []
    for link_fn, params in zip(model.link_fns, prev_link_params):
        if not isinstance(params, dict):
            continue
        if hasattr(link_fn, "intercept") and "intercept" in params:
            link_fn.intercept.data.copy_(torch.as_tensor(
                float(params["intercept"]), dtype=link_fn.intercept.dtype, device=link_fn.intercept.device))
        if hasattr(link_fn, "log_scale") and "scale" in params:
            scale = max(float(params["scale"]), 1e-8)
            link_fn.log_scale.data.copy_(torch.as_tensor(
                math.log(scale), dtype=link_fn.log_scale.dtype, device=link_fn.log_scale.device))
        if hasattr(link_fn, "beta1") and "beta1" in params:
            link_fn.beta1.data.copy_(torch.as_tensor(
                float(params["beta1"]), dtype=link_fn.beta1.dtype, device=link_fn.beta1.device))
            link_fn.beta2.data.copy_(torch.as_tensor(
                float(params["beta2"]), dtype=link_fn.beta2.dtype, device=link_fn.beta2.device))
            link_fn.beta3.data.copy_(torch.as_tensor(
                float(params["beta3"]), dtype=link_fn.beta3.dtype, device=link_fn.beta3.device))
            if hasattr(link_fn, "log_beta4") and "beta4" in params:
                beta4_scale = abs(float(params["beta4"]))
                if not math.isfinite(beta4_scale) or beta4_scale <= 0:
                    raise ValueError('Initialization beta4 must be finite and nonzero')
                link_fn.log_beta4.data.copy_(torch.as_tensor(
                    math.log(beta4_scale), dtype=link_fn.log_beta4.dtype, device=link_fn.log_beta4.device))
        if hasattr(link_fn, "raw_coef"):
            coef = [params[k] for k in sorted(params) if k.startswith("raw_coef_")]
            if coef:
                arr = torch.as_tensor(coef, dtype=link_fn.raw_coef.dtype, device=link_fn.raw_coef.device)
                link_fn.raw_coef.data[:min(arr.numel(), link_fn.raw_coef.numel())] = arr[:link_fn.raw_coef.numel()]
        if hasattr(link_fn, "first_threshold") and "first_threshold" in params:
            link_fn.first_threshold.data.copy_(torch.as_tensor(
                float(params["first_threshold"]), dtype=link_fn.first_threshold.dtype, device=link_fn.first_threshold.device))
            deltas = [params[k] for k in sorted(params) if k.startswith("raw_delta_")]
            if deltas and hasattr(link_fn, "raw_delta"):
                arr = torch.as_tensor(deltas, dtype=link_fn.raw_delta.dtype, device=link_fn.raw_delta.device)
                link_fn.raw_delta.data[:min(arr.numel(), link_fn.raw_delta.numel())] = arr[:link_fn.raw_delta.numel()]


def _shift_link_location(model: CommonLatentProcessLCMM, delta: torch.Tensor) -> None:
    """Shift link outputs by ``-delta`` for R-style latent intercept starts."""
    for link_fn in model.link_fns:
        if hasattr(link_fn, "intercept") and hasattr(link_fn, "_scale"):
            link_fn.intercept.data.add_(delta.to(link_fn.intercept.dtype) * link_fn._scale().detach())
        elif hasattr(link_fn, "beta3") and hasattr(link_fn, "log_beta4"):
            beta4 = link_fn._scale().detach()
            link_fn.beta3.data.add_(delta.to(link_fn.beta3.dtype) * beta4.to(link_fn.beta3.dtype))
        elif hasattr(link_fn, "raw_coef"):
            link_fn.raw_coef.data[0].sub_(delta.to(link_fn.raw_coef.dtype))


def _start_scores(model: CommonLatentProcessLCMM,
                  tensors: dict,
                  base: np.ndarray,
                  start_strategy: str) -> tuple[np.ndarray, np.ndarray]:
    X_np = tensors["X"].detach().cpu().numpy()
    Y_np = tensors["Y"].detach().cpu().numpy()
    sidx_np = tensors["subject_idx"].detach().cpu().numpy()
    N = int(tensors["N"])
    latent = X_np @ base
    if model.has_non_linear_links or model.M > 1:
        gy_t, _ = model._transform_continuous_links(
            tensors["Y"].to(dtype=model.beta.dtype, device=model.beta.device)
        )
        gy_np = gy_t.detach().cpu().numpy()
        y_start = gy_np.mean(axis=1)
        link_resid = y_start - latent
        first_resid = gy_np[:, 0] - latent
    else:
        y_start = Y_np[:, 0]
        link_resid = y_start - latent
        first_resid = link_resid

    time_obs = tensors["time_obs"].detach().cpu().numpy()
    counts = np.bincount(sidx_np, minlength=N).clip(min=1)
    strategy = (start_strategy or "residual_quantile").lower()
    if strategy == "time_slope":
        centered_t = time_obs - np.bincount(sidx_np, weights=time_obs, minlength=N)[sidx_np] / counts[sidx_np]
        centered_y = y_start - np.bincount(sidx_np, weights=y_start, minlength=N)[sidx_np] / counts[sidx_np]
        numer = np.bincount(sidx_np, weights=centered_t * centered_y, minlength=N)
        denom = np.bincount(sidx_np, weights=centered_t ** 2, minlength=N)
        scores = numer / np.maximum(denom, 1e-8)
    elif strategy == "first_marker":
        scores = np.bincount(sidx_np, weights=first_resid, minlength=N) / counts
    elif strategy == "link_mean":
        scores = np.bincount(sidx_np, weights=y_start, minlength=N) / counts
    else:
        scores = np.bincount(sidx_np, weights=link_resid, minlength=N) / counts
    return scores, y_start


def _trajectory_kmeans_groups(X_np: np.ndarray,
                              y_start: np.ndarray,
                              sidx_np: np.ndarray,
                              N: int,
                              K: int,
                              p: int) -> np.ndarray:
    coefs = np.zeros((N, p), dtype=np.float64)
    counts = np.bincount(sidx_np, minlength=N)
    for i in range(N):
        mask = sidx_np == i
        if counts[i] >= p:
            coef, *_ = np.linalg.lstsq(X_np[mask], y_start[mask], rcond=None)
            coefs[i, :len(coef)] = coef[:p]
        elif counts[i] > 0:
            coefs[i, 0] = float(np.mean(y_start[mask]))
    scale = coefs.std(axis=0)
    scale = np.where(scale < 1e-8, 1.0, scale)
    z = (coefs - coefs.mean(axis=0)) / scale
    order_score = z[:, 1] if p > 1 else z[:, 0]
    order = np.argsort(order_score)
    centers = []
    for chunk in np.array_split(order, K):
        centers.append(z[chunk].mean(axis=0))
    centers = np.asarray(centers, dtype=np.float64)
    labels = np.zeros(N, dtype=np.int64)
    for _ in range(25):
        dist = ((z[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
        new_labels = dist.argmin(axis=1)
        if np.array_equal(new_labels, labels):
            break
        labels = new_labels
        for k in range(K):
            if np.any(labels == k):
                centers[k] = z[labels == k].mean(axis=0)
    center_order = np.argsort(centers[:, 1] if p > 1 else centers[:, 0])
    remap = {old: new for new, old in enumerate(center_order)}
    return np.asarray([remap[int(x)] for x in labels], dtype=np.int64)


def _subject_coef_scale(X_np: np.ndarray,
                        y_start: np.ndarray,
                        sidx_np: np.ndarray,
                        N: int,
                        p: int) -> np.ndarray:
    """Estimate data-adaptive fixed-effect perturbation scales."""
    coefs = np.zeros((N, p), dtype=np.float64)
    counts = np.bincount(sidx_np, minlength=N)
    used = np.zeros(N, dtype=bool)
    for i in range(N):
        mask = sidx_np == i
        if counts[i] >= p:
            coef, *_ = np.linalg.lstsq(X_np[mask], y_start[mask], rcond=None)
            coefs[i, :min(p, len(coef))] = coef[:p]
            used[i] = True
        elif counts[i] > 0:
            coefs[i, 0] = float(np.mean(y_start[mask]))
            used[i] = True
    if not used.any():
        return np.ones(p, dtype=np.float64) * 0.10
    scale = np.nanstd(coefs[used], axis=0)
    scale = np.where(np.isfinite(scale), scale, 0.0)
    if p > 0:
        scale[0] = float(np.clip(scale[0], 0.05, 1.50))
    if p > 1:
        scale[1:] = np.clip(scale[1:], 0.02, 0.75)
    return np.maximum(scale, 1e-4)


def _regularized_covariance(cov: np.ndarray,
                            min_std: np.ndarray,
                            max_std: np.ndarray) -> np.ndarray:
    cov = np.asarray(cov, dtype=np.float64)
    cov = 0.5 * (cov + cov.T)
    diag = np.diag(cov).copy()
    diag = np.where(np.isfinite(diag), diag, 0.0)
    std = np.sqrt(np.maximum(diag, 0.0))
    std = np.clip(np.maximum(std, min_std), 1e-5, max_std)
    with np.errstate(divide="ignore", invalid="ignore"):
        corr = cov / np.outer(np.sqrt(np.maximum(diag, 1e-12)), np.sqrt(np.maximum(diag, 1e-12)))
    corr = np.nan_to_num(corr, nan=0.0, posinf=0.0, neginf=0.0)
    corr = 0.5 * (corr + corr.T)
    np.fill_diagonal(corr, 1.0)
    eigval, eigvec = np.linalg.eigh(corr)
    eigval = np.clip(eigval, 1e-4, None)
    corr = (eigvec * eigval) @ eigvec.T
    d = np.sqrt(np.maximum(np.diag(corr), 1e-12))
    corr = corr / np.outer(d, d)
    return corr * np.outer(std, std)


def _latent_beta_covariance(X_np: np.ndarray,
                            y_start: np.ndarray,
                            gy_np: Optional[np.ndarray],
                            sidx_np: np.ndarray,
                            N: int,
                            p: int,
                            scale_mode: str = "narrow") -> np.ndarray:
    """Approximate the one-class beta covariance used by R random(minit)."""
    if gy_np is not None:
        X_fit = np.repeat(X_np, gy_np.shape[1], axis=0)
        y_fit = gy_np.reshape(-1)
    else:
        X_fit = X_np
        y_fit = y_start
    if X_fit.shape[0] <= p:
        base_cov = np.eye(p, dtype=np.float64) * 0.01
    else:
        coef, *_ = np.linalg.lstsq(X_fit, y_fit, rcond=None)
        resid = y_fit - X_fit @ coef
        dof = max(int(X_fit.shape[0] - p), 1)
        sigma2 = float(np.dot(resid, resid) / dof)
        xtx = X_fit.T @ X_fit
        ridge = 1e-8 * max(float(np.trace(xtx)) / max(p, 1), 1.0)
        base_cov = sigma2 * np.linalg.pinv(xtx + ridge * np.eye(p))
    subject_scale = _subject_coef_scale(X_np, y_start, sidx_np, N, p)
    if scale_mode == "wide":
        min_std = 0.20 * subject_scale
        max_std = np.maximum(1.50 * subject_scale, min_std + 1e-4)
    else:
        min_std = np.maximum(0.05 * subject_scale, 0.03)
        max_std = np.minimum(0.35 * subject_scale, 0.25)
        if p > 0:
            min_std[0] = max(float(0.05 * subject_scale[0]), 0.05)
            max_std[0] = min(float(0.35 * subject_scale[0]), 0.40)
    max_std = np.maximum(max_std, min_std + 1e-4)
    return _regularized_covariance(base_cov, min_std, max_std)


def _sample_mvn_rows(K: int,
                     mean: np.ndarray,
                     cov: np.ndarray,
                     dtype: torch.dtype,
                     device: torch.device) -> torch.Tensor:
    mean_t = torch.as_tensor(mean, dtype=torch.float64, device="cpu").reshape(1, -1)
    cov_t = torch.as_tensor(cov, dtype=torch.float64, device="cpu")
    eye = torch.eye(cov_t.shape[0], dtype=torch.float64, device="cpu")
    try:
        chol = torch.linalg.cholesky(cov_t + 1e-6 * eye)
    except Exception:
        diag = torch.diagonal(cov_t).clamp_min(1e-6)
        chol = torch.diag(torch.sqrt(diag))
    noise = torch.randn(K, mean_t.shape[1], dtype=torch.float64, device="cpu") @ chol.T
    return (mean_t + noise).to(dtype=dtype, device=device)


def _sample_mvn_vector(mean: np.ndarray, cov: np.ndarray) -> np.ndarray:
    mean_t = torch.as_tensor(mean, dtype=torch.float64, device="cpu").reshape(-1)
    if mean_t.numel() == 0:
        return np.asarray([], dtype=np.float64)
    cov_t = torch.as_tensor(cov, dtype=torch.float64, device="cpu")
    eye = torch.eye(cov_t.shape[0], dtype=torch.float64, device="cpu")
    try:
        chol = torch.linalg.cholesky(cov_t + 1e-8 * eye)
    except Exception:
        diag = torch.diagonal(cov_t).clamp_min(1e-8)
        chol = torch.diag(torch.sqrt(diag))
    noise = torch.randn(1, mean_t.numel(), dtype=torch.float64, device="cpu") @ chol.T
    return (mean_t + noise.squeeze(0)).numpy()


def _randn_like_cpu(param: torch.Tensor) -> torch.Tensor:
    return torch.randn(param.shape, dtype=torch.float64, device="cpu").to(
        dtype=param.dtype, device=param.device)


def _jitter_from_previous(model, tensors, beta_coordinates='canonical'):
    """Perturb beta links in latent location, rather than CDF units.

    Shape and scale proposals retain their existing budgets. Recentring the
    link at an observed median prevents a small beta4 from multiplying an
    otherwise ordinary location perturbation by orders of magnitude.
    """
    anchors = {}
    with torch.no_grad():
        for marker, module in enumerate(model.link_fns):
            if beta_coordinates == 'median' and isinstance(module, BetaLink) and module.beta3.requires_grad:
                reference = tensors['Y'][:, marker].median().reshape(1)
                anchors[f'link_fns.{marker}.beta3'] = [
                    module, module._rescale(reference), module(reference).reshape_as(module.beta3)]
        for name, param in model.named_parameters():
            if not param.requires_grad:
                continue
            scale = 0.10
            if name == 'pi_logits': scale = 0.15
            elif 'log_beta4' in name: scale = 2.50
            elif 'link_fns' in name and 'intercept' in name: scale = 5.00
            elif 'link_fns' in name and 'log_scale' in name: scale = 2.00
            elif 'link_fns' in name: scale = 0.80
            noise = scale * _randn_like_cpu(param)
            if name in anchors:
                anchors[name][2] = anchors[name][2] + noise
            else:
                param.add_(noise)
        for module, reference, location in anchors.values():
            alpha, beta = module._shape()
            lower, tail = module._beta_tail(reference, alpha, beta)
            centered = module._scale() * location
            module.beta3.copy_(torch.where(lower, tail-centered, 1-(tail+centered)).reshape_as(module.beta3))
    return 'training_median_beta_link' if anchors else 'canonical_parameters'


def _parameter_noise_scale(name: str,
                           param: torch.Tensor,
                           tensors: dict) -> float:
    n_obs = max(int(tensors.get("N_obs", 1)), 1)
    M = max(int(tensors.get("M", 1)), 1)
    per_marker_n = max(n_obs // M, 1)
    if name == "log_sigma":
        return float(np.clip(math.sqrt(1.0 / (2.0 * per_marker_n)), 0.03, 0.20))
    if "chol_D" in name:
        return 0.08
    if "outcome_intercepts" in name:
        return 0.10
    if "outcome_loadings_raw" in name:
        return 0.08
    if "log_scale" in name or "log_beta4" in name:
        return 0.15
    if "intercept" in name and "link_fns" in name:
        scale = float(torch.exp(param.detach().abs().clamp(max=3)).mean().cpu()) if param.numel() else 1.0
        return float(np.clip(0.05 * scale, 0.05, 0.30))
    if "beta1" in name or "beta2" in name:
        return 0.20
    if "beta3" in name:
        return 0.10
    if "raw_coef" in name or "raw_delta" in name or "first_threshold" in name:
        return 0.10
    return 0.05


def _iter_lcmm_gridsearch_like_nonbeta_specs(model: CommonLatentProcessLCMM):
    """Yield non-class parameters in R ``fit$best`` parameter scale/order."""
    include_chol = model.chol_D is not None and not (model.M > 1 and model.q == 1)
    if include_chol:
        for idx in range(model.chol_D.numel()):
            yield ("direct", f"chol_D[{idx}]", model.chol_D, idx)
    if model.outcome_intercepts is not None:
        for idx in range(model.outcome_intercepts.numel()):
            yield ("direct", f"outcome_intercepts[{idx}]", model.outcome_intercepts, idx)
    if model.outcome_loadings_raw is not None:
        for idx in range(model.outcome_loadings_raw.numel()):
            yield ("softplus_positive", f"outcome_loadings[{idx}]", model.outcome_loadings_raw, idx)
    for idx in range(model.log_sigma.numel()):
        yield ("positive", f"std.err[{idx}]", model.log_sigma, idx)
    for m, link_fn in enumerate(model.link_fns):
        for name, param in link_fn.named_parameters(recurse=False):
            if name == "log_scale":
                yield ("positive", f"link_fns.{m}.scale", param, 0)
            elif name == "log_beta4":
                yield ("positive", f"link_fns.{m}.beta4", param, 0)
            else:
                for idx in range(param.numel()):
                    yield ("direct", f"link_fns.{m}.{name}[{idx}]", param, idx)


def _lcmm_gridsearch_like_spec_value(spec: tuple) -> float:
    kind, name, param, idx = spec
    value = param.detach().reshape(-1)[idx]
    if kind == "positive":
        if name.endswith('.beta4'):
            return float(value.exp().cpu())
        return float(torch.exp(value.clamp(-8, 8)).cpu())
    if kind == "softplus_positive":
        return float((torch.nn.functional.softplus(value) + 1e-4).cpu())
    return float(value.cpu())


def _set_lcmm_gridsearch_like_spec_value(spec: tuple, value: float) -> None:
    kind, name, param, idx = spec
    if kind == "positive":
        if name.endswith('.beta4'):
            if not math.isfinite(value) or value <= 0:
                raise ValueError('Sampled beta4 must be finite and positive')
            target = math.log(float(value))
        else:
            target = math.log(max(float(value), 1e-8))
    elif kind == "softplus_positive":
        target = math.log(math.expm1(max(float(value) - 1e-4, 1e-8)))
    else:
        target = float(value)
    param.data.reshape(-1)[idx] = torch.as_tensor(
        target, dtype=param.dtype, device=param.device)


def _lcmm_gridsearch_like_spec_noise_scale(spec: tuple, tensors: dict) -> float:
    kind, name, param, _ = spec
    value = abs(_lcmm_gridsearch_like_spec_value(spec))
    if kind in {"positive", "softplus_positive"}:
        return float(np.clip(0.10 * max(value, 0.1), 0.01, 0.30))
    if "chol_D" in name:
        return 0.08
    if "outcome_intercepts" in name:
        return 0.10
    if "intercept" in name and "link_fns" in name:
        return float(np.clip(0.05 * max(value, 1.0), 0.05, 0.30))
    return _parameter_noise_scale(name, param, tensors)


def _lcmm_gridsearch_like_source_vector(
        model: CommonLatentProcessLCMM) -> tuple[np.ndarray, list[str], list[tuple]]:
    values: list[float] = []
    names: list[str] = []
    specs: list[tuple] = []
    beta_np = model.beta.detach().cpu().numpy()
    for j in range(1, model.p):
        values.append(float(beta_np[0, j]))
        names.append(f"beta[0,{j}]")
        specs.append(("beta", j))
    for spec in _iter_lcmm_gridsearch_like_nonbeta_specs(model):
        _, name, param, _ = spec
        if param is None or not param.requires_grad:
            continue
        values.append(_lcmm_gridsearch_like_spec_value(spec))
        names.append(name)
        specs.append(spec)
    return np.asarray(values, dtype=np.float64), names, specs


def _set_lcmm_gridsearch_like_source_vector(
        model: CommonLatentProcessLCMM,
        vector: np.ndarray,
        specs: list[tuple]) -> None:
    vector = np.asarray(vector, dtype=np.float64).reshape(-1)
    with torch.no_grad():
        for value, spec in zip(vector, specs):
            if spec[0] == "beta":
                _, j = spec
                model.beta.data[0, j] = torch.as_tensor(
                    float(value), dtype=model.beta.dtype, device=model.beta.device)
            else:
                _set_lcmm_gridsearch_like_spec_value(spec, float(value))
        if model.p > 0:
            model.beta.data[0, 0] = 0.0
        model.pi_logits.data.zero_()


def _source_vector_fallback_stds(
        model: CommonLatentProcessLCMM,
        tensors: dict,
        specs: list[tuple],
        names: list[str]) -> np.ndarray:
    out = np.full(len(specs), 0.05, dtype=np.float64)
    for i, spec in enumerate(specs):
        if spec[0] == "beta":
            out[i] = 0.05
            continue
        out[i] = _lcmm_gridsearch_like_spec_noise_scale(spec, tensors)
    return np.clip(out, 1e-6, 10.0)


def _regularize_start_covariance(cov: np.ndarray,
                                 fallback_stds: np.ndarray) -> np.ndarray:
    cov = np.asarray(cov, dtype=np.float64)
    n = cov.shape[0]
    cov = 0.5 * (cov + cov.T)
    diag = np.diag(cov).copy()
    diag = np.where(np.isfinite(diag), diag, 0.0)
    std = np.sqrt(np.maximum(diag, 0.0))
    max_std = np.maximum(10.0 * fallback_stds, 1e-4)
    min_std = np.minimum(0.05 * fallback_stds, max_std)
    std = np.clip(np.maximum(std, min_std), 1e-6, max_std)
    with np.errstate(divide="ignore", invalid="ignore"):
        corr = cov / np.outer(np.sqrt(np.maximum(diag, 1e-12)), np.sqrt(np.maximum(diag, 1e-12)))
    corr = np.nan_to_num(corr, nan=0.0, posinf=0.0, neginf=0.0)
    corr = 0.5 * (corr + corr.T)
    np.fill_diagonal(corr, 1.0)
    eigval, eigvec = np.linalg.eigh(corr)
    eigval = np.clip(eigval, 1e-5, None)
    corr = (eigvec * eigval) @ eigvec.T
    d = np.sqrt(np.maximum(np.diag(corr), 1e-12))
    corr = corr / np.outer(d, d)
    out = corr * np.outer(std, std)
    if not np.isfinite(out).all():
        out = np.diag(np.maximum(fallback_stds, 1e-6) ** 2)
    return out.reshape(n, n)


def _estimate_lcmm_gridsearch_like_source_covariance(
        model: CommonLatentProcessLCMM,
        tensors: dict,
        max_dim: int = 40) -> tuple[np.ndarray, np.ndarray, list[str]]:
    mean, names, specs = _lcmm_gridsearch_like_source_vector(model)
    dim = int(mean.size)
    if dim == 0 or dim > max_dim:
        return mean, np.empty((0, 0), dtype=np.float64), names
    fallback_stds = _source_vector_fallback_stds(model, tensors, specs, names)
    work_estimate = tensors['Y'].numel() * dim**2
    if work_estimate > 20_000_000:
        model._start_covariance_diagnostics = {
            'method': 'diagonal_approximation', 'fallback_reason': 'curvature_work_limit',
            'curvature_work_estimate': work_estimate, 'curvature_work_limit': 20_000_000,
        }
        return mean, np.diag(fallback_stds**2), names
    steps = np.maximum(1e-4, 1e-4 * (np.abs(mean) + 1.0))
    # Positive-scale coordinates have no absolute finite-difference floor:
    # an otherwise valid tiny beta4 must never be perturbed through zero.
    for i, spec in enumerate(specs):
        if spec[0] in {"positive", "softplus_positive"}:
            lower = 1e-4 if spec[0] == "softplus_positive" else 0.0
            distance = mean[i] - lower
            steps[i] = min(0.25 * distance,
                           max(1e-4 * distance, 16 * abs(np.spacing(mean[i]))))
    original_state = deepcopy(model.state_dict())
    covariance_diagnostics = {"method": "observed_hessian", "invalid_trials": 0,
                              "positive_domain_steps": True, "dimension": dim}
    model._start_covariance_diagnostics = covariance_diagnostics

    def fallback(reason):
        covariance_diagnostics.update(method="diagonal_approximation", fallback_reason=reason)
        return mean, np.diag(fallback_stds ** 2), names

    def loss_at(vec: np.ndarray) -> float:
        try:
            _set_lcmm_gridsearch_like_source_vector(model, vec, specs)
            with torch.no_grad():
                loss = model(
                    tensors["X"], tensors["Z"], tensors["Y"],
                    tensors["subject_idx"], tensors["N"])
            value = float(loss.detach().cpu())
        except (FloatingPointError, ValueError):
            value = np.inf
        if not math.isfinite(value):
            covariance_diagnostics["invalid_trials"] += 1
        return value if math.isfinite(value) else np.inf

    hessian = np.zeros((dim, dim), dtype=np.float64)
    try:
        if not np.isfinite(steps).all() or np.any(steps <= 0):
            return fallback("no_representable_domain_step")
        base_loss = loss_at(mean)
        if not math.isfinite(base_loss):
            return fallback("nonfinite_initial_likelihood")
        for i in range(dim):
            hi = steps[i]
            plus = mean.copy()
            minus = mean.copy()
            plus[i] += hi
            minus[i] -= hi
            f_plus = loss_at(plus)
            f_minus = loss_at(minus)
            if not math.isfinite(f_plus) or not math.isfinite(f_minus):
                return fallback("nonfinite_finite_difference_trial")
            hessian[i, i] = (f_plus - 2.0 * base_loss + f_minus) / (hi * hi)
            for j in range(i + 1, dim):
                hj = steps[j]
                pp = mean.copy()
                pm = mean.copy()
                mp = mean.copy()
                mm = mean.copy()
                pp[i] += hi
                pp[j] += hj
                pm[i] += hi
                pm[j] -= hj
                mp[i] -= hi
                mp[j] += hj
                mm[i] -= hi
                mm[j] -= hj
                value = (
                    loss_at(pp) - loss_at(pm) - loss_at(mp) + loss_at(mm)
                ) / (4.0 * hi * hj)
                if not math.isfinite(value):
                    return fallback("nonfinite_finite_difference_trial")
                hessian[i, j] = value
                hessian[j, i] = value
    finally:
        # Also restores identification coordinates and partially applied trials.
        model.load_state_dict(original_state)

    if not np.isfinite(hessian).all():
        return fallback("nonfinite_finite_difference_hessian")
    hessian = 0.5 * (hessian + hessian.T)
    try:
        eigval, eigvec = np.linalg.eigh(hessian)
        covariance_diagnostics["raw_min_information_eigenvalue"] = float(eigval[0])
        positive = eigval[np.isfinite(eigval) & (eigval > 1e-8)]
        floor = max(float(np.min(positive)) * 1e-3, 1e-8) if positive.size else 1e-6
        eigval = np.clip(eigval, floor, None)
        cov = (eigvec * (1.0 / eigval)) @ eigvec.T
    except np.linalg.LinAlgError:
        return fallback("hessian_eigendecomposition_failed")
    return mean, _regularize_start_covariance(cov, fallback_stds), names


def _apply_lcmm_gridsearch_like_full_vector_start(
        model: CommonLatentProcessLCMM,
        tensors: dict,
        base_beta: np.ndarray,
        beta_cov: np.ndarray,
        scale_mode: str = "narrow",
        source_covariance: Optional[np.ndarray] = None,
        source_names: Optional[list[str]] = None) -> None:
    """R-like ``random(minit)`` start using one full parameter vector.

    R's multlcmm expands the one-class model into a K-class parameter vector,
    fixes class-membership starts at zero, fixes latent intercept starts at
    zero, then samples the remaining vector in one multivariate draw from the
    minit covariance. FastLCMM mirrors that vector layout and uses a Fast-side
    minit Hessian covariance when available, falling back to diagonal scales.
    """
    base_beta = np.asarray(base_beta, dtype=np.float64).reshape(-1)
    beta_cov = np.asarray(beta_cov, dtype=np.float64)
    if beta_cov.ndim != 2 or beta_cov.shape[0] != model.p:
        beta_cov = np.eye(model.p, dtype=np.float64) * 0.01
    beta_diag = np.diag(beta_cov).copy()
    beta_diag = np.where(np.isfinite(beta_diag), beta_diag, 0.0)
    beta_std = np.sqrt(np.maximum(beta_diag, 1e-8))
    source_cov = np.asarray(source_covariance, dtype=np.float64) if source_covariance is not None else None
    source_ok = (
        source_cov is not None
        and source_cov.ndim == 2
        and source_cov.shape[0] == source_cov.shape[1]
        and source_cov.shape[0] >= max(model.p - 1, 0)
        and np.isfinite(source_cov).all()
    )

    mean_parts: list[np.ndarray] = []
    fallback_std_parts: list[np.ndarray] = []
    beta_specs: list[tuple[int, int, int]] = []
    value_specs: list[tuple[tuple, int]] = []
    source_indices: list[Optional[int]] = []
    entry_kinds: list[str] = []
    cursor = 0

    def append_array(values: np.ndarray,
                     std: np.ndarray,
                     source_idx: Optional[int | list[int]],
                     kind: str) -> tuple[int, int]:
        nonlocal cursor
        values = np.asarray(values, dtype=np.float64).reshape(-1)
        std = np.asarray(std, dtype=np.float64).reshape(-1)
        if values.size == 0:
            return cursor, cursor
        if std.size == 1:
            std = np.full(values.size, float(std[0]), dtype=np.float64)
        std = np.where(np.isfinite(std), std, 0.0)
        std = np.clip(std, 1e-6, 10.0)
        start = cursor
        cursor += values.size
        mean_parts.append(values)
        fallback_std_parts.append(std)
        if isinstance(source_idx, list):
            source_indices.extend(source_idx[:values.size])
        else:
            source_indices.extend([source_idx] * values.size)
        entry_kinds.extend([kind] * values.size)
        return start, cursor

    # R random(minit) sets class-membership parameters and latent intercept
    # class offsets to zero. Only the class-specific slopes are sampled from
    # the one-class fixed-effect neighborhood, in variable-major order.
    for j in range(1, model.p):
        std = beta_std[j] if j < beta_std.size else 0.05
        if source_ok and (j - 1) < source_cov.shape[0]:
            std = math.sqrt(max(float(source_cov[j - 1, j - 1]), 1e-8))
        std = float(np.clip(std, 1e-5, 2.0))
        mean = base_beta[j] if j < base_beta.size else 0.0
        for k in range(model.K):
            start, _ = append_array(
                np.asarray([mean]), np.asarray([std]), j - 1, "beta")
            beta_specs.append((k, j, start))

    scale_multiplier = 2.0 if str(scale_mode).lower() == "wide" else 1.0
    next_source_idx = max(model.p - 1, 0)
    for spec in _iter_lcmm_gridsearch_like_nonbeta_specs(model):
        _, _, param, _ = spec
        if param is None or not param.requires_grad:
            continue
        value = np.asarray([_lcmm_gridsearch_like_spec_value(spec)], dtype=np.float64)
        scale = scale_multiplier * _lcmm_gridsearch_like_spec_noise_scale(spec, tensors)
        start, _ = append_array(
            value, np.asarray([scale], dtype=np.float64), next_source_idx, "nonbeta")
        value_specs.append((spec, start))
        next_source_idx += 1

    if mean_parts:
        mean = np.concatenate(mean_parts)
        fallback_std = np.concatenate(fallback_std_parts)
        cov = np.diag(fallback_std * fallback_std)
        if source_ok:
            for i, source_i in enumerate(source_indices):
                if source_i is None or source_i >= source_cov.shape[0]:
                    continue
                cov[i, i] = max(float(source_cov[source_i, source_i]), 1e-12)
                if entry_kinds[i] != "nonbeta":
                    continue
                for j in range(i + 1, len(source_indices)):
                    source_j = source_indices[j]
                    if (entry_kinds[j] == "nonbeta"
                            and source_j is not None
                            and source_j < source_cov.shape[0]):
                        cov[i, j] = float(source_cov[source_i, source_j])
                        cov[j, i] = cov[i, j]
            cov = _regularize_start_covariance(cov, fallback_std)
        # Keep the joint proposal inside its actual positive parameter domain.
        # Reject complete draws, rather than clipping a sampled beta4 to a floor.
        positive_entries = [(idx, 1e-4 if spec[0] == "softplus_positive" else 0.0)
                            for spec, idx in value_specs
                            if spec[0] in {"positive", "softplus_positive"}]
        attempts = 0
        fallback_to_mean = False
        for attempts in range(1, 33):
            draw = _sample_mvn_vector(mean, cov)
            if np.isfinite(draw).all() and all(draw[idx] > lower for idx, lower in positive_entries):
                break
        else:
            draw = mean.copy()
            fallback_to_mean = True
        model._start_sampler_diagnostics = {
            "start_draw_attempts": attempts, "start_draw_max_attempts": 32,
            "start_draw_domain": "positive_scales_joint_rejection",
            "start_draw_fallback_to_mean": fallback_to_mean,
        }
    else:
        draw = np.asarray([], dtype=np.float64)

    with torch.no_grad():
        if model.p > 0:
            model.beta.data[:, 0].zero_()
        for k, j, idx in beta_specs:
            model.beta.data[k, j] = torch.as_tensor(
                float(draw[idx]), dtype=model.beta.dtype, device=model.beta.device)
        for spec, start in value_specs:
            _set_lcmm_gridsearch_like_spec_value(spec, float(draw[start]))
        model.pi_logits.data.zero_()
        model.pi_logits.data[-1] = 0.0


def _is_lcmm_gridsearch_like_strategy(strategy: str) -> bool:
    return (strategy or "").lower().startswith("lcmm_gridsearch_like")


def _is_full_vector_minit_strategy(strategy: str) -> bool:
    key = (strategy or "").lower()
    return _is_lcmm_gridsearch_like_strategy(key) or key.startswith("random_minit_full_vector")


def _is_random_minit_strategy(strategy: str) -> bool:
    key = (strategy or "").lower()
    return key in {"random_minit", "random_minit_narrow", "random_minit_wide"}


def _random_minit_scale(strategy: str) -> tuple[float, float]:
    key = (strategy or "").lower()
    if key.endswith("_wide"):
        return 1.15, 0.55
    if key.endswith("_narrow"):
        return 0.50, 0.25
    return 0.75, 0.35


def _full_vector_minit_scale_mode(strategy: str) -> str:
    return "wide" if (strategy or "").lower().endswith("_wide") else "narrow"


def _lcmm_gridsearch_like_sampler_label(strategies: list[str] | tuple[str, ...]) -> str:
    modes = set()
    for strategy in strategies:
        key = (strategy or "").lower()
        if not _is_lcmm_gridsearch_like_strategy(key):
            continue
        modes.add("wide" if key.endswith("_wide") else "narrow")
    if not modes:
        return "mixed"
    if modes == {"narrow"}:
        return "lcmm_gridsearch_like_narrow_full_vector_diagonal_covariance"
    if modes == {"wide"}:
        return "lcmm_gridsearch_like_wide_full_vector_diagonal_covariance"
    return "lcmm_gridsearch_like_multiscale_full_vector_diagonal_covariance"


def _full_vector_minit_sampler_label(strategies: list[str] | tuple[str, ...]) -> str:
    modes = set()
    families = set()
    for strategy in strategies:
        key = (strategy or "").lower()
        if not _is_full_vector_minit_strategy(key):
            continue
        modes.add(_full_vector_minit_scale_mode(key))
        families.add("lcmm_gridsearch_like" if _is_lcmm_gridsearch_like_strategy(key) else "random_minit_full_vector")
    if not modes:
        return "mixed"
    if families == {"lcmm_gridsearch_like"}:
        return _lcmm_gridsearch_like_sampler_label(strategies)
    family = "random_minit_full_vector" if families == {"random_minit_full_vector"} else "mixed_full_vector_minit"
    if modes == {"narrow"}:
        return f"{family}_narrow_diagonal_covariance"
    if modes == {"wide"}:
        return f"{family}_wide_diagonal_covariance"
    return f"{family}_multiscale_diagonal_covariance"


def _marker_trajectory_kmeans_groups(X_np: np.ndarray,
                                     gy_np: np.ndarray,
                                     sidx_np: np.ndarray,
                                     N: int,
                                     K: int,
                                     p: int) -> np.ndarray:
    """Cluster subjects on marker-specific trajectory coefficients."""
    M = int(gy_np.shape[1]) if gy_np.ndim == 2 else 1
    coefs = np.zeros((N, M * p), dtype=np.float64)
    counts = np.bincount(sidx_np, minlength=N)
    for i in range(N):
        mask = sidx_np == i
        if counts[i] <= 0:
            continue
        for m in range(M):
            col = m * p
            if counts[i] >= p:
                coef, *_ = np.linalg.lstsq(X_np[mask], gy_np[mask, m], rcond=None)
                coefs[i, col:col + min(p, len(coef))] = coef[:p]
            else:
                coefs[i, col] = float(np.mean(gy_np[mask, m]))

    scale = coefs.std(axis=0)
    scale = np.where(scale < 1e-8, 1.0, scale)
    z = (coefs - coefs.mean(axis=0)) / scale
    if z.shape[1] > 1:
        _, _, vt = np.linalg.svd(z, full_matrices=False)
        order_score = z @ vt[0]
    else:
        order_score = z[:, 0]
    order = np.argsort(order_score)
    centers = []
    for chunk in np.array_split(order, K):
        centers.append(z[chunk].mean(axis=0))
    centers = np.asarray(centers, dtype=np.float64)
    labels = np.zeros(N, dtype=np.int64)
    for _ in range(50):
        dist = ((z[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
        new_labels = dist.argmin(axis=1)
        if np.array_equal(new_labels, labels):
            break
        labels = new_labels
        for k in range(K):
            if np.any(labels == k):
                centers[k] = z[labels == k].mean(axis=0)
    center_score = centers @ vt[0] if z.shape[1] > 1 else centers[:, 0]
    center_order = np.argsort(center_score)
    remap = {old: new for new, old in enumerate(center_order)}
    return np.asarray([remap[int(x)] for x in labels], dtype=np.int64)


def _init_from_prev(model: CommonLatentProcessLCMM,
                    prev: FastMultLCMMResult,
                    tensors: dict,
                    start_strategy: str = "residual_quantile",
                    split_rank: int = 0):
    """Initialize a K-class multlcmm fit from a previous result.

    A one-class model supplies the deterministic base for separated starts;
    subject-level scores create groups without external class labels. When
    expanding an already fitted mixture, existing components are copied and
    one component is duplicated with its prior weight split among the copies.
    Split ranks cycle through components ordered by prior size, giving later
    starts different parents. The prior split preserves the inherited density
    in real arithmetic; existing numerical prior/covariance protection can
    perturb it near a protected boundary.
    """
    y0_mean = float(tensors["y_means"][0])
    y0_std = float(tensors["y_stds"][0])
    y_means = np.asarray(tensors["y_means"], dtype=float)
    y_stds = np.asarray(tensors["y_stds"], dtype=float)
    copy_K = min(int(prev.ng), int(model.K))
    strategy_name = (start_strategy or "residual_quantile").lower()
    lcmm_beta_cov = None
    lcmm_base_beta = None
    lcmm_scale_mode = "narrow"

    with torch.no_grad():
        for k in range(copy_K):
            b = np.asarray(prev.latent_fixef[k], dtype=float)
            model.beta.data[k, :min(model.p, len(b))] = torch.as_tensor(
                b[:min(model.p, len(b))],
                dtype=model.beta.dtype,
                device=model.beta.device,
            )
            if k == 0:
                model.beta.data[k, 0] = 0.0
        for k in range(copy_K, model.K):
            if (prev.ng == 1 and model.K > 1
                    and (_is_random_minit_strategy(strategy_name)
                         or _is_full_vector_minit_strategy(strategy_name))):
                model.beta.data[k].zero_()
            else:
                nn.init.normal_(model.beta.data[k:k + 1], 0.0, 0.25)

        if (getattr(prev, "outcome_intercepts", None) is not None
                and model.M > 1
                and model.outcome_intercepts is not None):
            alpha_orig = np.asarray(prev.outcome_intercepts, dtype=float)[:model.M]
            gamma_orig = np.asarray(prev.outcome_loadings, dtype=float)[:model.M]
            alpha_s = (alpha_orig + gamma_orig * y0_mean - y_means[:model.M]) / np.maximum(y_stds[:model.M], 1e-8)
            gamma_s = gamma_orig * y0_std / np.maximum(y_stds[:model.M], 1e-8)
            model.outcome_intercepts.data[:model.M - 1] = torch.as_tensor(
                alpha_s[1:model.M], dtype=model.outcome_intercepts.dtype, device=model.outcome_intercepts.device)
            vals = np.maximum(gamma_s[1:model.M], 1e-4)
            raw = np.log(np.expm1(np.maximum(vals - 1e-4, 1e-8)))
            model.outcome_loadings_raw.data[:len(raw)] = torch.as_tensor(
                raw, dtype=model.outcome_loadings_raw.dtype, device=model.outcome_loadings_raw.device)

        # K-class starts for nonlinear links must be scored on the inherited
        # one-class link scale, not on freshly initialized link parameters.
        _copy_link_params(model, prev)

        if prev.ng == 1 and model.K > 1:
            X_np = tensors["X"].detach().cpu().numpy()
            sidx_np = tensors["subject_idx"].detach().cpu().numpy()
            N = int(tensors["N"])
            base = model.beta.data[0].detach().cpu().numpy().copy()
            scores, y_start = _start_scores(model, tensors, base, start_strategy)
            if model.has_non_linear_links or model.M > 1:
                with torch.no_grad():
                    gy_start, _ = model._transform_continuous_links(
                        tensors["Y"].to(dtype=model.beta.dtype, device=model.beta.device)
                    )
                gy_np = gy_start.detach().cpu().numpy()
            else:
                gy_np = None
            grouped_start = True
            if _is_random_minit_strategy(strategy_name) or _is_full_vector_minit_strategy(strategy_name):
                grouped_start = False
                base_t = torch.as_tensor(base, dtype=model.beta.dtype, device=model.beta.device)
                if _is_full_vector_minit_strategy(strategy_name):
                    lcmm_scale_mode = _full_vector_minit_scale_mode(strategy_name)
                    lcmm_beta_cov = _latent_beta_covariance(
                        X_np, y_start, gy_np, sidx_np, N, model.p,
                        scale_mode=lcmm_scale_mode)
                    lcmm_base_beta = base.copy()
                    model.beta.data[:, :] = base_t.reshape(1, -1)
                    if model.p > 0:
                        model.beta.data[:, 0].zero_()
                    model.pi_logits.data.zero_()
                else:
                    coef_scale = _subject_coef_scale(X_np, y_start, sidx_np, N, model.p)
                    coef_scale_t = torch.as_tensor(
                        coef_scale, dtype=model.beta.dtype, device=model.beta.device
                    ).reshape(1, model.p)
                    noise = torch.randn(model.K, model.p, dtype=torch.float64, device="cpu").to(
                        dtype=model.beta.dtype, device=model.beta.device)
                    noise = noise - noise.mean(dim=0, keepdim=True)
                    beta_noise_scale, logits_noise_scale = _random_minit_scale(strategy_name)
                    model.beta.data[:, :] = base_t.reshape(1, -1)
                    model.beta.data[:, :].add_(beta_noise_scale * noise * coef_scale_t)
                    if model.p > 0:
                        score_q = np.quantile(
                            scores[np.isfinite(scores)],
                            np.linspace(0.15, 0.85, model.K),
                        ) if np.isfinite(scores).any() else np.zeros(model.K)
                        score_q = score_q - float(np.mean(score_q))
                        score_q = np.clip(score_q, -2.0 * coef_scale[0], 2.0 * coef_scale[0])
                        model.beta.data[:, 0].add_(torch.as_tensor(
                            score_q, dtype=model.beta.dtype, device=model.beta.device
                        ))
                    if model.K > 1:
                        logits = torch.randn(model.K, dtype=torch.float64, device="cpu").to(
                            dtype=model.pi_logits.dtype, device=model.pi_logits.device) * logits_noise_scale
                        logits[-1] = 0.0
                        model.pi_logits.data[:model.K] = logits
            elif strategy_name == "marker_trajectory_kmeans":
                if gy_np is not None:
                    subject_group = _marker_trajectory_kmeans_groups(
                        X_np, gy_np, sidx_np, N, model.K, model.p)
                else:
                    subject_group = _trajectory_kmeans_groups(
                        X_np, y_start, sidx_np, N, model.K, model.p)
            elif strategy_name == "trajectory_kmeans":
                subject_group = _trajectory_kmeans_groups(
                    X_np, y_start, sidx_np, N, model.K, model.p)
            else:
                order = np.argsort(scores)
                subject_group = np.zeros(N, dtype=np.int64)
                for k, chunk in enumerate(np.array_split(order, model.K)):
                    subject_group[chunk] = k
            if grouped_start:
                for k in range(model.K):
                    mask = subject_group[sidx_np] == k
                    if mask.sum() >= model.p:
                        if gy_np is not None:
                            X_fit = np.repeat(X_np[mask], model.M, axis=0)
                            y_fit = gy_np[mask].reshape(-1)
                        else:
                            X_fit = X_np[mask]
                            y_fit = y_start[mask]
                        beta_k, *_ = np.linalg.lstsq(X_fit, y_fit, rcond=None)
                        model.beta.data[k, :len(beta_k)] = torch.as_tensor(
                            beta_k, dtype=model.beta.dtype, device=model.beta.device)
                    else:
                        model.beta.data[k] = torch.as_tensor(
                            base + (k - (model.K - 1) / 2.0) * 0.1,
                            dtype=model.beta.dtype, device=model.beta.device)

            if model.K > 1 and model.p > 0:
                shift = model.beta.data[0, 0].detach().clone()
                if torch.isfinite(shift).item() and abs(float(shift.cpu())) > 1e-8:
                    _shift_link_location(model, shift)
                    model.beta.data[:, 0].sub_(shift)
                model.beta.data[0, 0] = 0.0

        if getattr(prev, "stderr", None) is not None and len(prev.stderr) > 0:
            sigma = np.asarray(prev.stderr, dtype=float) / np.maximum(tensors["y_stds"], 1e-8)
            sigma = np.maximum(sigma[:model.M], 1e-6)
            model.log_sigma.data[:len(sigma)] = torch.log(torch.as_tensor(
                sigma, dtype=model.log_sigma.dtype, device=model.log_sigma.device))
        if getattr(prev, "ranef_var", None) is not None and np.asarray(prev.ranef_var).size > 0:
            scales = np.array([y0_std] + ([y0_std / tensors["time_scale"]] if model.q == 2 else []))
            if getattr(prev, "_covariance_time_scale_corrected", False):
                D = np.asarray(prev.ranef_var, dtype=float) / (scales[:, None] * scales[None, :])
            else:
                D = np.asarray(prev.ranef_var, dtype=float) / (y0_std ** 2)
            D = D[:model.q, :model.q] + 1e-8 * np.eye(model.q)
            if model.q == 1:
                model.chol_D.data[0] = 0.5 * math.log(max(float(D[0, 0]), 1e-8))
            else:
                L = np.linalg.cholesky(D)
                model.chol_D.data[0] = math.log(max(float(L[0, 0]), 1e-8))
                model.chol_D.data[1] = float(L[1, 0])
                model.chol_D.data[2] = math.log(max(float(L[1, 1]), 1e-8))
        model.pi_logits.data.zero_()
        if getattr(prev, "proportions", None) is not None and len(prev.proportions) >= model.K:
            prop = np.asarray(prev.proportions, dtype=float)[:model.K]
            prop = np.maximum(prop, 1e-8)
            prop = prop / prop.sum()
            logits = np.log(prop / prop[-1])
            model.pi_logits.data[:model.K] = torch.as_tensor(
                logits, dtype=model.pi_logits.dtype, device=model.pi_logits.device)
        model.pi_logits.data[-1] = 0.0
        if 1 < int(prev.ng) < model.K:
            # Duplicate a fitted component and split its prior weight. This
            # preserves the previous mixture density before perturbing starts.
            previous_props = np.asarray(prev.proportions, dtype=float)
            previous_props = previous_props / previous_props.sum()
            if isinstance(split_rank, bool) or not isinstance(split_rank, int) or split_rank < 0:
                raise ValueError('split_rank must be a nonnegative integer')
            rank = split_rank % int(prev.ng)
            parent = int(np.argsort(-previous_props, kind='stable')[rank])
            extra = model.K - int(prev.ng)
            expanded_props = np.empty(model.K, dtype=float)
            expanded_props[:int(prev.ng)] = previous_props
            split_weight = previous_props[parent] / (extra + 1)
            expanded_props[parent] = split_weight
            for k in range(int(prev.ng), model.K):
                model.beta.data[k].copy_(model.beta.data[parent])
                expanded_props[k] = split_weight
            expanded_props = np.maximum(expanded_props, 1e-12)
            logits = np.log(expanded_props / expanded_props[-1])
            model.pi_logits.data.copy_(torch.as_tensor(
                logits, dtype=model.pi_logits.dtype, device=model.pi_logits.device))
            model._component_split_diagnostics = {
                'split_source_classes': int(prev.ng), 'split_parent_component': parent,
                'split_parent_prior_rank': rank, 'split_added_components': extra,
                'split_parent_policy': 'descending_prior_cycle',
                'split_prior_floor_active': bool((model._class_probs() <= 1e-10).any()),
            }
        if _is_full_vector_minit_strategy(strategy_name) and prev.ng == 1 and model.K > 1:
            if lcmm_beta_cov is None:
                lcmm_beta_cov = np.eye(model.p, dtype=np.float64) * 0.01
            if lcmm_base_beta is None:
                lcmm_base_beta = model.beta.data[0].detach().cpu().numpy().copy()
            _apply_lcmm_gridsearch_like_full_vector_start(
                model, tensors, lcmm_base_beta, lcmm_beta_cov,
                scale_mode=lcmm_scale_mode,
                source_covariance=getattr(prev, "random_start_covariance", None),
                source_names=getattr(prev, "random_start_names", None))


def _current_ll(model, tensors) -> float:
    try:
        with torch.no_grad():
            loss = model(
                tensors["X"], tensors["Z"], tensors["Y"],
                tensors["subject_idx"], tensors["N"],
            )
    except FloatingPointError as exc:
        model._last_numerical_error = str(exc)
        return -np.inf
    ll = -float(loss.item())
    return ll if _valid_loglik(ll) else -np.inf


def _set_link_requires_grad(model: CommonLatentProcessLCMM, requires_grad: bool) -> list[tuple[nn.Parameter, bool]]:
    previous = []
    for link_fn in model.link_fns:
        for param in link_fn.parameters():
            previous.append((param, bool(param.requires_grad)))
            param.requires_grad_(requires_grad)
    return previous


def _restore_requires_grad(previous: list[tuple[nn.Parameter, bool]]) -> None:
    for param, requires_grad in previous:
        param.requires_grad_(requires_grad)


def _lbfgs_loop(model, tensors, maxiter: int, tol: float) -> tuple[float, bool, int, str]:
    params = [p for p in model.parameters() if p.requires_grad]
    if not params or maxiter <= 0:
        return _current_ll(model, tensors), False, 0, ""
    opt = torch.optim.LBFGS(
        params, lr=1.0, max_iter=20, history_size=20,
        line_search_fn="strong_wolfe", tolerance_grad=min(1e-8, 1e-4 / max(tensors["N"], 1)),
        tolerance_change=min(tol, 1e-12) if model.beta.dtype == torch.float64 else tol,
    )
    prev = _current_ll(model, tensors)
    if not _valid_loglik(prev):
        error = getattr(model, '_last_numerical_error', 'non-finite initial likelihood')
        model._optimization_diagnostics = {'score_satisfied': False, 'error': error}
        return -np.inf, False, 0, error
    best = prev
    best_state = deepcopy(model.state_dict())
    conv = False
    last_iter = 0
    error = ""
    valid_state = deepcopy(model.state_dict())

    def closure():
        opt.zero_grad()
        loss = model(
            tensors["X"], tensors["Z"], tensors["Y"],
            tensors["subject_idx"], tensors["N"],
        )
        # Normalize optimizer steps, but diagnose/report the total likelihood.
        # A large N should not change the statistical convergence threshold.
        scaled_loss = loss / max(tensors["N"], 1)
        scaled_loss.backward()
        return scaled_loss

    for it in range(maxiter):
        last_iter = it + 1
        try:
            opt.step(closure)
            ll = _current_ll(model, tensors)
        except Exception as exc:
            error = str(exc)
            model.load_state_dict(valid_state)
            break
        if not _valid_loglik(ll):
            error = "unstable or non-finite loglik"
            model.load_state_dict(valid_state)
            break
        if ll >= best:
            best = ll
            best_state = deepcopy(model.state_dict())
        valid_state = deepcopy(model.state_dict())
        if it > 5 and abs(ll - prev) < tol:
            score = _score_diagnostics(model, (tensors["X"], tensors["Z"], tensors["Y"], tensors["subject_idx"], tensors["N"]))
            model._optimization_diagnostics = dict(score, likelihood_stable=True)
            conv = score["score_satisfied"]
            if conv:
                break
        prev = ll
    model.load_state_dict(best_state)
    score = _score_diagnostics(model, (tensors["X"], tensors["Z"], tensors["Y"], tensors["subject_idx"], tensors["N"]))
    model._optimization_diagnostics = dict(score, likelihood_stable=bool(conv), error=error)
    conv = bool(conv and score["score_satisfied"] and not error)
    return best, conv, last_iter, error


def _adam_warmup(model, tensors, steps: int = 80, lr: float = 0.02) -> tuple[int, str]:
    params = [p for p in model.parameters() if p.requires_grad]
    if not params or steps <= 0:
        return 0, ""
    warm = torch.optim.Adam(params, lr=lr)
    done = 0
    error = ""
    valid_state = deepcopy(model.state_dict())
    initial_ll = _current_ll(model, tensors)
    best_ll = initial_ll
    best_state = deepcopy(valid_state)
    for _ in range(steps):
        warm.zero_grad()
        try:
            loss_w = model(
                tensors["X"], tensors["Z"], tensors["Y"],
                tensors["subject_idx"], tensors["N"],
            )
        except FloatingPointError as exc:
            error = str(exc)
            model.load_state_dict(valid_state)
            break
        if not torch.isfinite(loss_w):
            error = "non-finite warmup loss"
            model.load_state_dict(valid_state)
            break
        current_ll = -float(loss_w.detach())
        if current_ll > best_ll:
            best_ll = current_ll
            best_state = deepcopy(model.state_dict())
        valid_state = deepcopy(model.state_dict())
        try:
            loss_w.backward()
            torch.nn.utils.clip_grad_norm_(params, 50.0)
            warm.step()
        except RuntimeError as exc:
            error = str(exc)
            model.load_state_dict(valid_state)
            break
        done += 1
    terminal_ll = _current_ll(model, tensors)
    if not _valid_loglik(terminal_ll):
        error = error or "non-finite final warmup state"
    elif terminal_ll > best_ll:
        best_ll = terminal_ll
        best_state = deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    model._warmup_diagnostics = {
        'warmup_initial_loglik': initial_ll, 'warmup_terminal_loglik': terminal_ll,
        'warmup_best_loglik': best_ll, 'warmup_state_restored': bool(terminal_ll < best_ll),
        'warmup_error': error,
    }
    return done, error


def _fit_one(model, tensors, maxiter: int, tol: float, optimizer_strategy: str = "staged"):
    strategy = (optimizer_strategy or "adam_lbfgs").lower()
    initial_ll = _current_ll(model, tensors)
    diag = {
        "initial_loglik": initial_ll,
        "final_loglik": initial_ll,
        "conv": False,
        "niter": 0,
        "optimizer_strategy": strategy,
        "warmup_steps": 0,
        "stage1_loglik": np.nan,
        "stage1_niter": 0,
        "error": "",
    }
    if not _valid_loglik(initial_ll):
        diag['error'] = getattr(model, '_last_numerical_error', 'non-finite initial likelihood')
        model._optimization_diagnostics = diag
        return -np.inf, False, 0, diag

    best_stage_ll = initial_ll
    best_stage_state = deepcopy(model.state_dict())
    best_stage = 'initial'

    if model.has_non_linear_links and strategy in {"staged", "staged_lbfgs"}:
        previous = _set_link_requires_grad(model, False)
        if maxiter <= 1:
            stage_iter = 0
        else:
            stage_iter = min(maxiter - 1, max(3, min(8, maxiter // 3 if maxiter >= 9 else maxiter)))
        try:
            stage_ll, _, stage_nit, stage_error = _lbfgs_loop(model, tensors, stage_iter, tol)
            diag["stage1_loglik"] = stage_ll
            diag["stage1_niter"] = stage_nit
            if stage_error:
                diag["error"] = stage_error
        finally:
            _restore_requires_grad(previous)
        if stage_ll > best_stage_ll:
            best_stage_ll = stage_ll
            best_stage_state = deepcopy(model.state_dict())
            best_stage = 'fixed_links_lbfgs'

    if model.has_non_linear_links and strategy in {"adam_lbfgs", "staged", "staged_lbfgs"}:
        steps, warm_error = _adam_warmup(model, tensors, steps=80, lr=0.02)
        diag["warmup_steps"] = steps
        diag.update(getattr(model, '_warmup_diagnostics', {}))
        if warm_error:
            diag["error"] = warm_error
        warm_ll = _current_ll(model, tensors)
        if warm_ll > best_stage_ll:
            best_stage_ll = warm_ll
            best_stage_state = deepcopy(model.state_dict())
            best_stage = 'adam_warmup'

    remaining = maxiter
    if strategy in {"staged", "staged_lbfgs"}:
        remaining = max(maxiter - int(diag["stage1_niter"]), 1)
    best, conv, last_iter, error = _lbfgs_loop(model, tensors, remaining, tol)
    diag['terminal_lbfgs_loglik'] = best
    diag['stage_state_restored'] = bool(best < best_stage_ll)
    if best < best_stage_ll:
        model.load_state_dict(best_stage_state)
        best = best_stage_ll
        # A checkpoint from an earlier stage has not passed the final joint
        # optimization/stability check. Re-evaluate the full score, and never
        # inherit convergence from the discarded terminal state.
        conv = False
        score = _score_diagnostics(model, (tensors['X'], tensors['Z'], tensors['Y'],
                                         tensors['subject_idx'], tensors['N']))
        model._optimization_diagnostics = dict(score, likelihood_stable=False, error=error)
    else:
        best_stage = 'joint_lbfgs'
    diag['retained_stage'] = best_stage
    diag["final_loglik"] = best
    diag["conv"] = bool(conv)
    final_diagnostics = dict(model._optimization_diagnostics)
    final_diagnostics.pop("error", None)
    diag.update(final_diagnostics)
    diag["niter"] = int(last_iter + diag["stage1_niter"])
    if error:
        diag["error"] = error
    return best, conv, int(diag["niter"]), diag


def _normalize_start_strategies(start_strategies: Optional[list[str] | tuple[str, ...] | str]
                                ) -> tuple[list[str], str]:
    if start_strategies is None:
        requested = "default"
        # A diversified cycle is substantially more robust than repeated
        # random perturbations once a converged one-class minit is available.
        # rep>=5 covers one complete cycle; larger rep values repeat it.
        strategies = [
            "trajectory_kmeans",
            "residual_quantile",
            "time_slope",
            "link_mean",
            "random_minit",
        ]
    elif isinstance(start_strategies, str):
        requested = start_strategies
        strategies = [x.strip() for x in start_strategies.split(",") if x.strip()]
    else:
        strategies = [str(x).strip() for x in start_strategies if str(x).strip()]
        requested = ",".join(strategies)
    if not strategies:
        strategies = ["residual_quantile"]
    expanded = []
    for strategy in strategies:
        key = strategy.lower()
        if key in {"lcmm_gridsearch_like", "gridsearch_like", "r_gridsearch_like"}:
            expanded.append("lcmm_gridsearch_like_narrow")
        elif key in {"lcmm_gridsearch_like_narrow", "lcmm_gridsearch_like_wide"}:
            expanded.append(key)
        elif key in {"random_minit_full_vector", "full_vector_minit"}:
            expanded.append("random_minit_full_vector_narrow")
        elif key in {"random_minit_full_vector_narrow", "random_minit_full_vector_wide"}:
            expanded.append(key)
        elif key in {"random_minit", "random_minit_narrow", "random_minit_wide"}:
            expanded.append(key)
        else:
            expanded.append(strategy)
    return expanded, requested


def _resolve_effective_start_strategies(
        strategies: list[str],
        requested: str,
        B: Optional[FastMultLCMMResult],
        ng: int) -> list[str]:
    if B is not None:
        if int(getattr(B, "ng", 0)) != 1 and any(
                _is_full_vector_minit_strategy(strategy) for strategy in strategies):
            raise ValueError(
                "full-vector minit strategies require B from an ng=1 multlcmm fit")
        if int(getattr(B, "ng", 0)) == 1 and requested == "default" and any(
                item.get("link") == "beta" for item in (getattr(B, "link_params", None) or [])):
            # Marker-specific trajectories and broad full-vector starts explore
            # different link/latent-process basins. Explicit requests stay exact.
            return ["marker_trajectory_kmeans", "lcmm_gridsearch_like_wide",
                    "trajectory_kmeans", "residual_quantile", "random_minit"]
        return strategies
    if int(ng) <= 1 or requested == "default":
        return ["random"]
    raise ValueError(
        "explicit multlcmm start_strategies require B; fit an ng=1 model first "
        "or omit start_strategies to use independent random starts")


def multlcmm(data: pd.DataFrame,
             fixed: str,
             subject: str,
             ng: int = 1,
             mixture: Optional[str] = None,
             random: str = "~ 1",
             link: str | list[str] | tuple[str, ...] = "linear",
             intnodes: int | list[int] | tuple[int, ...] = 5,
             node_type: str = "quant",
             epsY: float = 0.5,
             n_categories: Optional[dict[str, int] | list[int] | tuple[int, ...] | int] = None,
             gh_nodes: int = 20,
             rep: int = 20,
             maxiter: int = 150,
             tol: float = 1e-5,
             B: Optional[FastMultLCMMResult] = None,
             optimizer_strategy: str = "staged",
             start_strategies: Optional[list[str] | tuple[str, ...] | str] = None,
             device: str = "cuda",
             dtype: str | torch.dtype = "auto",
             seed: int = 917,
             verbose: bool = True,
             n_finalists: int = 3,
             min_class_prop: float = 0.01,
             selection_policy: str = 'converged',
             class_support_policy: str = 'warn',
             beta_start_jitter: str = 'canonical',
             search_branches: int = 1) -> FastMultLCMMResult:
    """Fit a common-latent-process multivariate LCMM.

    Current stable scope:
    - continuous Gaussian outcomes with linear, beta, and splines links;
    - ordinal outcomes with thresholds links;
    - one shared latent process;
    - marker-specific links and residual standard deviations;
    - shared random intercept for nonlinear/ordinal multivariate links;
    - shared random intercept or random intercept+slope for all-linear outcomes.

    B is a previous fitted model supplying initial parameter estimates. Default
    beta starts use marker trajectories and a broad full-vector start; explicit
    start_strategies are preserved. Default fitted-mixture expansion keeps an
    unperturbed anchor and explores posterior-weighted trajectory split directions
    before falling back to random jitter. n_finalists bounds the number of final
    refinements (one suffices for an already converged non-beta K<=2 result).
    selection_policy='converged' prefers the best verified converged candidate.
    min_class_prop is a posterior-mean class-size diagnostic (default 0.01).
    class_support_policy='warn' retains small classes with a warning; 'filter'
    explicitly restricts selection. If no candidate satisfies the filter, a
    diagnostic fallback is returned with the constraint marked unsatisfied.
    search_branches=2 optionally retains one posterior-distinct, certified
    continuous random-intercept endpoint for the next K. It keeps rep optimizer
    calls and n_finalists refinements bounded; the inherited duplicate density
    is an unoptimized fallback. Explicit start strategies retain their behavior.

    Not yet included: class-membership covariates, BM/AR residual correlation,
    and survival.
    """
    validate_fit_controls(ng, rep, maxiter, tol)
    if isinstance(search_branches, bool) or not isinstance(search_branches, int) or search_branches not in {1, 2}:
        raise ValueError('search_branches must be 1 or 2')
    if not isinstance(beta_start_jitter, str) or beta_start_jitter not in {'canonical', 'median'}:
        raise ValueError("beta_start_jitter must be 'canonical' or 'median'")
    if isinstance(n_finalists, bool) or not isinstance(n_finalists, int) or n_finalists < 1:
        raise ValueError("n_finalists must be a positive integer")
    validate_selection_controls(ng, selection_policy, class_support_policy, min_class_prop)
    _, _, _, random_slope = validate_formula(fixed, mixture, random, data, ng)
    if not isinstance(gh_nodes, int) or gh_nodes < 1:
        raise ValueError("gh_nodes must be a positive integer")
    outcomes, _ = _parse_multivariate_formula(fixed)
    if isinstance(link, str):
        link_names = [link.lower()] * len(outcomes)
    else:
        link_names = [str(x).lower() for x in link]
    if len(link_names) != len(outcomes):
        raise ValueError("link must be a string or a list with one entry per outcome")
    if beta_start_jitter == 'median' and 'beta' in link_names and ng > 1 and B is None:
        raise ValueError("beta_start_jitter='median' requires B for a beta mixture fit")

    data_work = data.copy()
    inferred_categories: dict[str, int] = {}
    for outcome, link_name in zip(outcomes, link_names):
        if link_name == "thresholds":
            vals = sorted(data_work[outcome].dropna().unique().tolist())
            cat_map = {v: i for i, v in enumerate(vals)}
            data_work[outcome] = data_work[outcome].map(cat_map)
            inferred_categories[outcome] = len(vals)

    def _per_outcome_int(value, idx: int) -> int:
        if isinstance(value, (list, tuple)):
            return int(value[idx])
        return int(value)

    link_kwargs = []
    for idx, (outcome, link_name) in enumerate(zip(outcomes, link_names)):
        if link_name == "splines":
            link_kwargs.append({"intnodes": _per_outcome_int(intnodes, idx), "node_type": node_type})
        elif link_name == "beta":
            link_kwargs.append({"epsY": epsY})
        elif link_name == "thresholds":
            if isinstance(n_categories, dict):
                n_cat = int(n_categories.get(outcome, inferred_categories[outcome]))
            elif isinstance(n_categories, (list, tuple)):
                n_cat = int(n_categories[idx])
            elif n_categories is None:
                n_cat = inferred_categories[outcome]
            else:
                n_cat = int(n_categories)
            link_kwargs.append({"n_categories": n_cat})
        else:
            link_kwargs.append({"trainable": True})

    has_non_linear_links = any(name != "linear" for name in link_names)
    if has_non_linear_links and random_slope:
        raise ValueError("multlcmm with beta/splines/thresholds links currently supports random='~ 1'")

    dev = torch.device(device if device == "cuda" and torch.cuda.is_available() else "cpu")
    normalized_start_strategies, requested_start_strategies = _normalize_start_strategies(
        start_strategies)
    start_strategy_list = _resolve_effective_start_strategies(
        normalized_start_strategies, requested_start_strategies, B, ng)
    tensor_dtype = _resolve_torch_dtype(dtype, start_strategy_list)
    base_seed = int(seed)
    tens = _prepare_multivariate(
        data_work, fixed, subject, random, dev,
        tensor_dtype=tensor_dtype,
        standardize_y=False,
    )
    K, p, q, M = int(ng), int(tens["n_fixed"]), int(tens["n_random"]), int(tens["M"])

    # Data-dependent link ranges/knots are identical across starts. Prepare
    # them once, copying only the small link modules into each fresh model.
    link_template = CommonLatentProcessLCMM(
        1, p, q, M, link_names=link_names, link_kwargs=link_kwargs,
        gh_nodes=gh_nodes,
    ).to(device=dev, dtype=tensor_dtype)
    link_template.fit_links(data_work[outcomes].dropna().to_numpy(np.float64))

    def new_model(n_classes):
        candidate = CommonLatentProcessLCMM(
            n_classes, p, q, M, link_names=link_names, link_kwargs=link_kwargs,
            gh_nodes=gh_nodes,
        ).to(device=dev, dtype=tensor_dtype)
        candidate.link_fns = deepcopy(link_template.link_fns)
        return candidate

    total_rep = max(int(rep), 1)
    mode_supported = q == 1 and all(name in {'linear', 'beta', 'splines'} for name in link_names)
    mode_expansion = (search_branches == 2 and mode_supported and B is not None
        and 1 < int(B.ng) < K and requested_start_strategies == 'default' and total_rep > 1)
    bank = CandidateBank(selection_policy, class_support_policy,
                         keep=n_finalists+int(mode_expansion),
                         grouping_metadata='search_branch' if mode_expansion else None)
    optimized_start_count = 0
    mode_config = dict(K=K, p=p, q=q, M=M, link_names=link_names,
                       link_kwargs=link_kwargs, gh_nodes=gh_nodes)
    mode_diagnostics = {'requested_branches': search_branches,
        'allocation_enabled': mode_expansion, 'cached_anchor': {'enabled': False},
        'alternative': {'loaded': False, 'skip_reason': 'not_requested'}}
    rep_logliks = []
    rep_diagnostics = []
    effective_optimizer_strategy = optimizer_strategy
    if (any(name == "thresholds" for name in link_names)
            and (optimizer_strategy or "").lower() in {"staged", "staged_lbfgs", "adam_lbfgs"}):
        effective_optimizer_strategy = "lbfgs"
    full_vector_start_active = any(
        _is_full_vector_minit_strategy(strategy) for strategy in start_strategy_list)
    start_covariance_source_note = "not_applicable"
    if B is not None and int(getattr(B, "ng", 0)) == 1 and full_vector_start_active:
        existing_cov = np.asarray(
            getattr(B, "random_start_covariance", np.empty((0, 0))),
            dtype=np.float64,
        )
        if existing_cov.size == 0:
            start_covariance_source_note = "fast_observed_hessian"
            source_model = new_model(1)
            _init_from_prev(source_model, B, tens, start_strategy="residual_quantile")
            start_mean, start_cov, start_names = _estimate_lcmm_gridsearch_like_source_covariance(
                source_model, tens)
            B.random_start_mean = start_mean
            B.random_start_covariance = start_cov
            B.random_start_names = start_names
            B.random_start_covariance_diagnostics = getattr(
                source_model, "_start_covariance_diagnostics", {})
            if B.random_start_covariance_diagnostics.get("method") == "diagonal_approximation":
                start_covariance_source_note = "fast_diagonal_approximation"
            if start_cov.size == 0:
                start_covariance_source_note = "fast_diagonal_approximation"
        else:
            start_covariance_source_note = "cached_on_B"
    if verbose:
        print(f"fast_lcmm::multlcmm common latent process | ng={ng}, outcomes={outcomes}, link={link_names}, device={dev}")

    torch.manual_seed(base_seed)
    split_geometry=None
    split_geometry_prepared=False
    split_geometry_error=''
    split_geometry_diagnostics={}
    alternate_geometry = None
    alternate_geometry_prepared = False
    alternate_geometry_diagnostics = {}
    alternate_geometry_error = ''
    args = (tens['X'], tens['Z'], tens['Y'], tens['subject_idx'], tens['N'])
    alternative = None
    if mode_expansion:
        from ._modes import load_alternative
        anchor = new_model(K)
        alternative, mode_diagnostics['alternative'] = load_alternative(B, anchor, tens, mode_config)
        try:
            _init_from_prev(anchor, B, tens, start_strategy=start_strategy_list[0], split_rank=0)
            anchor_ll = _current_ll(anchor, tens)
            certificate = _record_candidate(bank, anchor, args,
                lambda: anchor.posterior_probs(*args), anchor_ll, False, 0, 0, K, min_class_prop,
                {'inherited_anchor': True, 'search_branch': 'primary'})
            mode_diagnostics['cached_anchor'] = {'enabled': True, 'optimized': False,
                'optimizer_calls': 0, 'loglik': anchor_ll, **certificate}
            split_geometry_prepared = True
            try:
                split_geometry = posterior_trajectory_geometry(anchor, tens, int(B.ng))
                split_geometry_diagnostics = dict(getattr(anchor, '_trajectory_geometry_diagnostics', {}))
            except (RuntimeError, ValueError, FloatingPointError) as error:
                split_geometry_error = str(error)
        except FloatingPointError as error:
            mode_diagnostics['cached_anchor'] = {'enabled': True, 'optimized': False,
                'optimizer_calls': 0, 'initialization_error': str(error)}
    alternate_budget = total_rep//2 if mode_expansion and alternative is not None else 0
    primary_budget = total_rep-alternate_budget
    mode_diagnostics['primary_optimizer_budget'] = primary_budget
    mode_diagnostics['alternate_optimizer_budget'] = alternate_budget
    for r in range(total_rep):
        split_index = r+int(mode_expansion)
        branch = 'primary'
        model = new_model(K)
        start_strategy = start_strategy_list[split_index % len(start_strategy_list)]
        jitter_coordinates = 'not_applied'
        try:
            if B is not None:
                split_options = {'split_rank': split_index} if 1 < int(B.ng) < K else {}
                alternate_slot = (r >= primary_budget if alternate_budget
                                  else mode_expansion and r == total_rep-1)
                if alternate_slot and alternative is not None:
                    from ._modes import init_alternative
                    branch = 'retained'
                    start_strategy = 'retained_mode_split'
                    direction_index = int(B.ng)+r-primary_budget
                    init_alternative(model, alternative, split_rank=direction_index)
                    if not alternate_geometry_prepared:
                        alternate_geometry_prepared = True
                        try:
                            alternate_geometry = posterior_trajectory_geometry(model, tens, int(B.ng))
                            alternate_geometry_diagnostics = dict(
                                getattr(model, '_trajectory_geometry_diagnostics', {}))
                        except (RuntimeError, ValueError, FloatingPointError) as error:
                            alternate_geometry_error = str(error)
                    if alternate_geometry_error:
                        model._component_split_diagnostics['split_geometry_fallback_error'] = alternate_geometry_error
                    model._component_split_diagnostics['split_geometry'] = alternate_geometry_diagnostics
                    if apply_posterior_trajectory_split(model, alternate_geometry, direction_index, tens):
                        jitter_coordinates = 'posterior_weighted_trajectory_split'
                    else:
                        jitter_coordinates = _jitter_from_previous(model, tens, beta_start_jitter)
                else:
                    _init_from_prev(model, B, tens, start_strategy=start_strategy, **split_options)
                use_trajectory_split=(bool(split_options) and requested_start_strategies=='default'
                                      and total_rep>1 and not alternate_slot)
                if use_trajectory_split and not split_geometry_prepared:
                    split_geometry_prepared=True
                    try:
                        split_geometry=posterior_trajectory_geometry(model,tens,int(B.ng))
                        split_geometry_diagnostics=dict(getattr(model,'_trajectory_geometry_diagnostics',{}))
                    except (RuntimeError,ValueError,FloatingPointError) as error:
                        split_geometry_error=str(error)
                if use_trajectory_split:
                    model._component_split_diagnostics['split_geometry']=split_geometry_diagnostics
                if use_trajectory_split and split_geometry_error:
                    model._component_split_diagnostics['split_geometry_fallback_error']=split_geometry_error
                if split_index > 0 and branch != 'retained' and not _is_full_vector_minit_strategy(start_strategy):
                    if use_trajectory_split and apply_posterior_trajectory_split(model,split_geometry,split_index,tens):
                        jitter_coordinates='posterior_weighted_trajectory_split'
                    else:
                        jitter_coordinates = _jitter_from_previous(model, tens, beta_start_jitter)
            else:
                _init_random(model)
                start_strategy = "random"
        except FloatingPointError as error:
            failed = {'rep': r+1, 'start_strategy': start_strategy, 'loglik': -np.inf,
                      'conv': False, 'niter': 0, 'initialization_error': str(error),
                      'search_branch': branch}
            rep_diagnostics.append(failed)
            rep_logliks.append(-np.inf)
            bank.add(-np.inf, None, False, 0, r+1,
                     {'posterior_valid': False, 'class_support_satisfied': False,
                      'min_class_prop': 0., 'max_class_prop': 0., 'hard_class_counts': []},
                     {'score': {'initialization_error': str(error)}, 'search_branch': branch})
            continue
        optimized_start_count += 1
        ll, conv, nit, fit_diag = _fit_one(model, tens, int(maxiter), tol, optimizer_strategy=effective_optimizer_strategy)
        if _is_full_vector_minit_strategy(start_strategy):
            fit_diag.update(getattr(model, "_start_sampler_diagnostics", {}))
            fit_diag["start_sampler"] = _full_vector_minit_sampler_label([start_strategy])
            fit_diag["start_scale_mode"] = _full_vector_minit_scale_mode(start_strategy)
            fit_diag["start_covariance_source"] = start_covariance_source_note
        rep_logliks.append(ll if _valid_loglik(ll) else -np.inf)
        rep_diag = {
            "rep": r + 1,
            "search_branch": branch,
            "split_start_index": direction_index if branch == 'retained' else split_index,
            "start_strategy": start_strategy,
            "initialization_jitter_coordinates": jitter_coordinates,
            "applied_initialization": (
                ("fitted_mixture_component_split" if int(B.ng) < K else "fitted_mixture_copy")
                + ("_with_trajectory_split" if jitter_coordinates=='posterior_weighted_trajectory_split'
                   else "_with_parameter_jitter" if split_index > 0 else "")
                if B is not None and 1 < int(B.ng) <= K else start_strategy),
            "loglik": ll if _valid_loglik(ll) else -np.inf,
            "conv": bool(conv),
            "niter": int(nit),
            **getattr(model, '_component_split_diagnostics', {}),
            **fit_diag,
        }
        args = (tens["X"], tens["Z"], tens["Y"], tens["subject_idx"], tens["N"])
        unperturbed_expansion = (B is not None and 1 < int(B.ng) < K and split_index == 0)
        # Optimizing a duplicated density can introduce rounding differences
        # without identifying the new component. Raw score convergence alone
        # cannot certify this starting family; refinement must supply positive
        # observed information before its endpoint is accepted.
        certified = _record_candidate(bank, model, args, lambda: model.posterior_probs(*args),
                                      ll, bool(conv and not unperturbed_expansion), nit, r+1, K, min_class_prop,
                                      {'search_branch': branch,
                                       'requires_information_certificate': unperturbed_expansion})
        rep_diag['requires_information_certificate'] = unperturbed_expansion
        rep_diag.update(certified)
        rep_diagnostics.append(rep_diag)
        rep_logliks[-1] = certified.get('evaluated_loglik', -np.inf)

    if mode_expansion:
        from ._modes import diverse_finalists
        finalists = diverse_finalists(bank, n_finalists)
    else:
        finalists = bank.finalists(n_finalists)
    finalist_limit = n_finalists
    if finalists and finalists[0].converged and K <= 2 and "beta" not in link_names:
        finalist_limit = 1
    for finalist in finalists[:finalist_limit]:
        polish_model = new_model(K)
        polish_model.load_state_dict(finalist.state)
        polish_iter = max(20, min(80, int(maxiter)))
        polish_ll, polish_conv, polish_nit, polish_error = _lbfgs_loop(
            polish_model, tens, polish_iter, tol)
        from ._stationarity import polish_stationarity
        precision = polish_stationarity(polish_model, tens, tol)
        precision_diagnostics = (precision.get('diagnostics', precision)
                                 if precision is not None else {})
        # A failed earlier line-search trial is historical evidence, not a
        # certificate for the state returned by a later successful precision
        # stage. Preserve the error while allowing that stage's complete
        # current-state certificate to determine convergence. _record_candidate
        # additionally rechecks the actual score and posterior below.
        precision_certified = bool(precision is not None and
                                   precision.get('converged', False))
        if precision is not None and 'loglik' in precision:
            polish_ll = precision['loglik']
            polish_conv = bool(precision['converged'])
            polish_nit += precision['iterations']
        if finalist.metadata.get('requires_information_certificate', False):
            polish_conv = bool(polish_conv and precision_certified)
        certified = _record_candidate(bank, polish_model, args,
            lambda: polish_model.posterior_probs(*args), polish_ll, polish_conv,
            finalist.niter+polish_nit, finalist.source_rep, K, min_class_prop,
            {'precision': precision, 'precision_certified': precision_certified,
             'search_branch': finalist.metadata.get('search_branch', 'primary')})
        rep_diagnostics.append({
            "rep": len(rep_diagnostics)+1, "start_strategy": "polish_finalist",
            "source_rep": finalist.source_rep, "initial_loglik": finalist.loglik,
            "search_branch": finalist.metadata.get('search_branch', 'primary'),
            "loglik": polish_ll, "conv": bool(polish_conv), "niter": int(polish_nit),
            "optimizer_strategy": "lbfgs_polish", "error": polish_error,
            **getattr(polish_model, '_optimization_diagnostics', {}),
            **precision_diagnostics, **certified,
            'precision_certified': precision_certified,
            'precision_recovered_optimizer_error': bool(polish_error and precision_certified),
            'preceding_optimizer_error': polish_error,
        })

    chosen, selection_status, constraint_satisfied = bank.choose()
    best_ll, best_state = chosen.loglik, chosen.state
    best_conv, best_iter, best_source_rep = chosen.converged, chosen.niter, chosen.source_rep
    selected_precision = chosen.metadata.get('precision')
    selected_precision_certified = bool(chosen.metadata.get('precision_certified', False))
    diagnostics = bank.report(chosen, selection_status, constraint_satisfied, chosen.metadata['score'])
    diagnostics['min_class_prop_threshold'] = float(min_class_prop)
    mode_diagnostics['optimized_start_count'] = optimized_start_count
    mode_diagnostics['refined_finalists'] = min(len(finalists), finalist_limit)
    diagnostics['mode_search'] = mode_diagnostics

    bm = new_model(K)
    bm.load_state_dict(best_state)
    selected_score = _score_diagnostics(
        bm, (tens["X"], tens["Z"], tens["Y"], tens["subject_idx"], tens["N"]))
    best_conv = bool(best_conv and selected_score["score_satisfied"])
    diagnostics['precision_certified'] = bool(selected_precision_certified and best_conv)
    bm.eval()
    with torch.no_grad():
        pp = bm.posterior_probs(tens["X"], tens["Z"], tens["Y"], tens["subject_idx"], tens["N"]).cpu().numpy()
        pi = bm._class_probs().cpu().numpy()
        beta_s = bm._latent_beta().cpu().numpy()
        alpha_s = bm._intercepts().cpu().numpy()
        gamma = bm._loadings().cpu().numpy()
        sigma_s = torch.exp(bm.log_sigma.clamp(-8, 8)).cpu().numpy()
        link_params = []
        for name, link_fn in zip(link_names, bm.link_fns):
            item = {"link": name}
            if hasattr(link_fn, "intercept"):
                item["intercept"] = float(link_fn.intercept.detach().cpu())
            if hasattr(link_fn, "_scale"):
                item["scale"] = float(link_fn._scale().detach().cpu())
            if hasattr(link_fn, "beta1"):
                item["beta1"] = float(link_fn.beta1.detach().cpu())
                item["beta2"] = float(link_fn.beta2.detach().cpu())
                item["beta3"] = float(link_fn.beta3.detach().cpu())
                item["beta4"] = float(link_fn._scale().detach().cpu())
            if hasattr(link_fn, "raw_coef"):
                raw = link_fn.raw_coef.detach().cpu().numpy()
                for j, value in enumerate(raw):
                    item[f"raw_coef_{j}"] = float(value)
            if hasattr(link_fn, "first_threshold"):
                item["first_threshold"] = float(link_fn.first_threshold.detach().cpu())
                raw_delta = link_fn.raw_delta.detach().cpu().numpy()
                for j, value in enumerate(raw_delta):
                    item[f"raw_delta_{j}"] = float(value)
            link_params.append(item)
        if q == 1 and M > 1:
            D_s = np.ones((1, 1), dtype=np.float64)
        else:
            D_s = bm._D().cpu().numpy()

    # multlcmm fixed effects live on the common latent-process scale.  Do
    # not back-transform them to any marker's original units; doing so breaks
    # K-class initialization from a one-class model.
    y0_mean = float(tens["y_means"][0])
    y0_std = float(tens["y_stds"][0])
    ts = float(tens["time_scale"])
    beta_orig = beta_s.copy()

    alpha_orig = np.zeros(M)
    gamma_orig = np.ones(M)
    stderr_orig = np.zeros(M)
    for m in range(M):
        alpha_orig[m] = float(tens["y_means"][m] + tens["y_stds"][m] * alpha_s[m] - gamma[m] * tens["y_stds"][m] * y0_mean / y0_std)
        gamma_orig[m] = float(gamma[m] * tens["y_stds"][m] / y0_std)
        stderr_orig[m] = float(sigma_s[m] * tens["y_stds"][m])
    ranef_var_orig = _covariance_original(D_s, y0_std, ts)

    # R multlcmm fixes the first latent intercept and includes K-1
    # class-membership logits. With all fixed covariates in mixture this is
    # (K-1) classmb + (K-1) latent intercepts + K*(p-1) slopes.
    n_beta = (K - 1) + (K - 1) + K * (p - 1) if K > 1 else K * (p - 1)
    n_residual = M
    # Match R lcmm::multlcmm parameter accounting for the common latent
    # process cases validated here: latent fixed/class-membership effects,
    # one residual standard error per marker, and marker link parameters.
    # A linear marker contributes two link parameters; nonlinear links expose
    # their own parameter count through LinkFunction.n_params.
    n_marker_links = sum(
        2 if name == "linear" else link.n_params
        for name, link in zip(link_names, bm.link_fns)
    )
    n_covariance = q * (q + 1) // 2 - 1
    npm = n_beta + n_residual + n_marker_links + n_covariance
    if has_non_linear_links or M > 1:
        loglik_orig = float(best_ll)
    else:
        # The optimizer works on standardized outcomes. R lcmm reports likelihoods
        # on the original outcome scale, so apply the Gaussian change-of-variables
        # correction before exposing loglik/AIC/BIC.
        log_jacobian = float(tens["N_obs"]) * float(np.log(tens["y_stds"]).sum())
        loglik_orig = float(best_ll) - log_jacobian
    bic = -2 * loglik_orig + npm * math.log(tens["N"])
    aic = -2 * loglik_orig + 2 * npm
    assigned = pp.argmax(axis=1)
    avg_pp = float(pp.max(axis=1).mean())
    pprob = pd.DataFrame(pp, columns=[f"prob_class{k+1}" for k in range(K)])
    pprob.insert(0, "subject_id", tens["subjects"])
    pprob.insert(1, "class", assigned + 1)

    optimization_notes = {
        **diagnostics,
        "requested_optimizer_strategy": optimizer_strategy,
        "effective_optimizer_strategy": effective_optimizer_strategy,
        "dtype": str(tensor_dtype).replace("torch.", ""),
        "requested_start_strategies": requested_start_strategies,
        "requested_beta_start_jitter": beta_start_jitter,
        "start_strategies": ",".join(start_strategy_list),
        "start_sampler": _full_vector_minit_sampler_label(start_strategy_list),
        "start_covariance_source": start_covariance_source_note,
        "start_covariance_diagnostics": getattr(B, "random_start_covariance_diagnostics", {}),
        "seed": base_seed,
        "seed_strategy": "single_cpu_rng_stream",
        "previous_model_expansion": bool(B is not None and 1 < int(B.ng) < K),
        "initialization_model_converged": bool(B.conv == 1) if B is not None else None,
        "initialization_model_loglik": float(B.loglik) if B is not None else None,
        "initialization_recipe": (
                ("fitted_mixture_component_split_then_trajectory_directions_or_jitter"
                 if requested_start_strategies=='default' and total_rep>1
                 else "fitted_mixture_component_split_then_parameter_jitter") if B is not None and 1 < int(B.ng) < K
            else "fitted_mixture_copy_then_parameter_jitter" if B is not None and int(B.ng) == K and K > 1
            else "one_class_strategy_cycle" if B is not None and int(B.ng) == 1
            else "independent_random_starts"),
        "requested_maxiter": int(maxiter),
        "effective_start_maxiter": int(maxiter),
        "selection_rule": selection_policy,
        "selection_status": selection_status,
        "selected_source_rep": best_source_rep,
        "selected_max_abs_score": selected_score["max_abs_score"],
        "numerical_guard_active": selected_score["numerical_guard_active"],
        "numerical_guard_reasons": selected_score["numerical_guard_reasons"],
        "min_class_prop_guard": float(min_class_prop),
        "selected_min_posterior_class_prop": float(pp.mean(axis=0).min()),
        "class_support_satisfied": bool(pp.mean(axis=0).min() >= min_class_prop),
        "requested_n_finalists": n_finalists,
        "refined_finalists": min(len(finalists), finalist_limit),
        "final_refinement_maxiter_per_candidate": max(20, min(80, int(maxiter))),
        "precision_polish": (
            "bounded_linear_random_intercept_float64"
            if all(name == 'linear' for name in link_names)
            else (
                selected_precision.get('diagnostics', selected_precision).get('precision_polish', 'none')
                if selected_precision is not None else 'none'
            )
        ),
        "precision_certified": diagnostics['precision_certified'],
        "mode_search": mode_diagnostics,
    }

    res = FastMultLCMMResult(
        fit_diagnostics=diagnostics,
        ng=K, outcomes=outcomes, loglik=float(loglik_orig), BIC=float(bic), AIC=float(aic),
        npm=int(npm), conv=1 if best_conv else 2, niter=int(best_iter),
        latent_fixef=beta_orig, outcome_intercepts=alpha_orig,
        outcome_loadings=gamma_orig, stderr=stderr_orig,
        link_params=link_params, ranef_var=ranef_var_orig,
        proportions=pi, pprob=pprob,
        assigned_class=assigned, subject_ids=tens["subjects"],
        avg_postprob=avg_pp, rep_logliks=rep_logliks, rep_diagnostics=rep_diagnostics,
        n_subjects=tens["N"], n_obs=tens["N_obs"],
        fixed_formula=fixed, random_formula=random,
        optimizer_strategy=effective_optimizer_strategy,
        start_strategy=",".join(start_strategy_list),
        optimization_notes=optimization_notes,
        _y_means=tens["y_means"], _y_stds=tens["y_stds"], _time_scale=ts,
        _loglik_scaled=float(best_ll),
    )
    res._model_kind = "multlcmm"
    res._covariance_time_scale_corrected = True
    res._model_config = mode_config
    res._model_state = {name: value.detach().cpu().clone() for name, value in bm.state_dict().items()}
    res._loglik_scale = "original"
    res._degree = tens["degree"]
    res.mixture_formula = mixture
    if search_branches == 2 and mode_supported and K > 1 and best_conv:
        from ._modes import export_alternative
        res._search_modes, mode_diagnostics['retention'] = export_alternative(
            bank, chosen, new_model, tens, mode_config, pp)
    else:
        res._search_modes = []
        mode_diagnostics['retention'] = {'enabled': False, 'retained_count': 0,
            'skip_reason': 'not_requested_or_supported_or_converged'}
    if verbose:
        res.summary()
    warn_fit(diagnostics, 'multlcmm')
    return res


def multlcmm_likelihood_diagnostic(data: pd.DataFrame,
                                   B: FastMultLCMMResult,
                                   fixed: Optional[str] = None,
                                   subject: str = "ID",
                                   random: Optional[str] = None,
                                   link: Optional[str | list[str] | tuple[str, ...]] = None,
                                   intnodes: int | list[int] | tuple[int, ...] = 5,
                                   node_type: str = "quant",
                                   epsY: float = 0.5,
                                   n_categories: Optional[dict[str, int] | list[int] | tuple[int, ...] | int] = None,
                                   gh_nodes: int = 20,
                                   start_strategy: str = "residual_quantile",
                                   device: str = "cuda",
                                   dtype: str | torch.dtype = "float64") -> dict:
    """Evaluate a multlcmm parameter set under the FastLCMM likelihood.

    This diagnostic intentionally does not optimize. It reconstructs the
    common-latent-process model from a stored ``FastMultLCMMResult`` (or a
    compatible result converted from an external parameter table), evaluates
    log-likelihood/BIC on the supplied data, and returns posterior summaries.
    It is designed for R-parameter and local-optimum audits. Float64 is the
    default so diagnostic rounding does not masquerade as likelihood mismatch.
    """
    fixed = fixed or B.fixed_formula
    random = random or B.random_formula or "~ 1"
    if not fixed:
        raise ValueError("fixed formula is required when B.fixed_formula is empty")
    outcomes, _ = _parse_multivariate_formula(fixed)
    if link is None:
        if getattr(B, "link_params", None):
            link_names = [str(item.get("link", "linear")).lower() for item in B.link_params]
        else:
            link_names = ["linear"] * len(outcomes)
    elif isinstance(link, str):
        link_names = [link.lower()] * len(outcomes)
    else:
        link_names = [str(x).lower() for x in link]
    if len(link_names) != len(outcomes):
        raise ValueError("link must have one entry per outcome")

    data_work = data.copy()
    inferred_categories: dict[str, int] = {}
    for outcome, link_name in zip(outcomes, link_names):
        if link_name == "thresholds":
            vals = sorted(data_work[outcome].dropna().unique().tolist())
            cat_map = {v: i for i, v in enumerate(vals)}
            data_work[outcome] = data_work[outcome].map(cat_map)
            inferred_categories[outcome] = len(vals)

    def _per_outcome_int(value, idx: int) -> int:
        if isinstance(value, (list, tuple)):
            return int(value[idx])
        return int(value)

    link_kwargs = []
    for idx, (outcome, link_name) in enumerate(zip(outcomes, link_names)):
        if link_name == "splines":
            link_kwargs.append({"intnodes": _per_outcome_int(intnodes, idx), "node_type": node_type})
        elif link_name == "beta":
            link_kwargs.append({"epsY": epsY})
        elif link_name == "thresholds":
            if isinstance(n_categories, dict):
                n_cat = int(n_categories.get(outcome, inferred_categories[outcome]))
            elif isinstance(n_categories, (list, tuple)):
                n_cat = int(n_categories[idx])
            elif n_categories is None:
                n_cat = inferred_categories[outcome]
            else:
                n_cat = int(n_categories)
            link_kwargs.append({"n_categories": n_cat})
        else:
            link_kwargs.append({"trainable": True})

    dev = torch.device(device if device == "cuda" and torch.cuda.is_available() else "cpu")
    tensor_dtype = _resolve_torch_dtype(dtype)
    tens = _prepare_multivariate(data_work, fixed, subject, random, dev,
                                tensor_dtype=tensor_dtype, standardize_y=False)
    model = CommonLatentProcessLCMM(
        int(B.ng), int(tens["n_fixed"]), int(tens["n_random"]), int(tens["M"]),
        link_names=link_names, link_kwargs=link_kwargs, gh_nodes=gh_nodes,
    ).to(device=dev, dtype=tensor_dtype)
    model.fit_links(data_work[outcomes].dropna().to_numpy(np.float64))
    _init_from_prev(model, B, tens, start_strategy=start_strategy)
    model.eval()
    with torch.no_grad():
        loglik = float(model.compute_loglik(
            tens["X"], tens["Z"], tens["Y"], tens["subject_idx"], tens["N"]
        ).item())
        pp = model.posterior_probs(
            tens["X"], tens["Z"], tens["Y"], tens["subject_idx"], tens["N"]
        ).cpu().numpy()
        class_prop = pp.mean(axis=0)
    npm = int(getattr(B, "npm", 0) or 0)
    bic = -2.0 * loglik + npm * math.log(int(tens["N"])) if npm > 0 else np.nan
    return {
        "loglik": loglik,
        "BIC": float(bic) if math.isfinite(float(bic)) else np.nan,
        "npm": npm,
        "n_subjects": int(tens["N"]),
        "n_obs": int(tens["N_obs"]),
        "avg_postprob": float(pp.max(axis=1).mean()),
        "min_class_prop": float(class_prop.min()),
        "max_class_prop": float(class_prop.max()),
        "link": link_names,
        "fixed_formula": fixed,
        "random_formula": random,
        "diagnostic": "evaluated_without_optimization",
        "dtype": str(tensor_dtype).replace("torch.", ""),
    }


def _read_parameter_csv(path: str | Path) -> dict[str, float]:
    df = pd.read_csv(path)
    if not {"parameter", "estimate"}.issubset(df.columns):
        raise ValueError("parameter CSV must contain 'parameter' and 'estimate' columns")
    out: dict[str, float] = {}
    for _, row in df.iterrows():
        name = str(row["parameter"]).strip()
        if not name or name in out:
            raise ValueError(f"Blank or duplicate parameter name: {name!r}")
        value = float(row["estimate"])
        if not math.isfinite(value):
            raise ValueError(f"Parameter {name!r} must be finite")
        out[name] = value
    return out


def _parameter_lookup(params: dict[str, float], *names: str, default: float | None = None) -> float:
    for name in names:
        if name in params:
            return float(params[name])
    if default is not None:
        return float(default)
    raise KeyError(f"missing parameter; tried {names}")


def multlcmm_result_from_r_parameters(path: str | Path,
                                      method: str = "mult_linear_beta",
                                      ng: int = 2,
                                      n_subjects: int = 0,
                                      n_obs: int = 0,
                                      loglik: float = np.nan,
                                      BIC: float = np.nan,
                                      AIC: float = np.nan,
                                      npm: int = 0,
                                      fixed_formula: Optional[str] = None,
                                      random_formula: str = "~ 1") -> FastMultLCMMResult:
    """Build a FastMultLCMMResult-shaped object from an R ``m$best`` CSV.

    The first supported target is the validation ``mult_linear_beta`` case.
    It maps R ``multlcmm`` parameter names to the FastLCMM diagnostic object
    without claiming that the original R optimizer state is reproduced.
    """
    method = method.lower()
    params = _read_parameter_csv(path)
    if method != "mult_linear_beta":
        raise NotImplementedError("R parameter import currently supports method='mult_linear_beta'")

    K = int(ng)
    if K != 2:
        raise NotImplementedError("mult_linear_beta R import currently supports ng=2")
    if not isinstance(fixed_formula, str) or fixed_formula.count("~") != 1:
        raise ValueError("An explicit fixed_formula is required to import R parameters")
    outcomes, rhs = _parse_multivariate_formula(fixed_formula)
    time_col, _ = polynomial_terms(rhs)
    _, _, degree, random_slope = validate_formula(fixed_formula, None, random_formula,
        pd.DataFrame(columns=outcomes+[time_col]), K)
    if len(outcomes) != 2 or degree != 2 or random_slope:
        raise NotImplementedError("R linear+beta import requires two outcomes, degree two and random intercept")
    latent = np.array([
        [
            0.0,
            _parameter_lookup(params, f"{time_col} class1"),
            _parameter_lookup(params, f"I({time_col}^2) class1"),
        ],
        [
            _parameter_lookup(params, "intercept class2"),
            _parameter_lookup(params, f"{time_col} class2"),
            _parameter_lookup(params, f"I({time_col}^2) class2"),
        ],
    ], dtype=np.float64)
    classmb = _parameter_lookup(params, "intercept class1")
    proportions = np.array([
        math.exp(classmb) / (1.0 + math.exp(classmb)),
        1.0 / (1.0 + math.exp(classmb)),
    ], dtype=np.float64)
    stderr = np.array([
        _parameter_lookup(params, "std.err 1"),
        _parameter_lookup(params, "std.err 2"),
    ], dtype=np.float64)
    link_params = [
        {
            "link": "linear",
            "intercept": _parameter_lookup(params, "Linear 1"),
            "scale": abs(_parameter_lookup(params, "Linear 2")),
        },
        {
            "link": "beta",
            "beta1": _parameter_lookup(params, "Beta1"),
            "beta2": _parameter_lookup(params, "Beta2"),
            "beta3": _parameter_lookup(params, "Beta3"),
            "beta4": abs(_parameter_lookup(params, "Beta4")),
        },
    ]
    return FastMultLCMMResult(
        ng=K, outcomes=outcomes, loglik=float(loglik), BIC=float(BIC),
        AIC=float(AIC), npm=int(npm), conv=0, niter=0,
        latent_fixef=latent, outcome_intercepts=np.zeros(2), outcome_loadings=np.ones(2),
        stderr=stderr, link_params=link_params, ranef_var=np.ones((1, 1)),
        proportions=proportions,
        pprob=pd.DataFrame(), assigned_class=np.array([], dtype=int),
        subject_ids=np.array([]), avg_postprob=np.nan,
        n_subjects=int(n_subjects), n_obs=int(n_obs),
        fixed_formula=fixed_formula, random_formula=random_formula,
    )


def multlcmm_result_from_fast_parameters(path: str | Path,
                                         ng: int = 2,
                                         outcomes: Optional[list[str]] = None,
                                         fixed_formula: str = "",
                                         random_formula: str = "~ 1",
                                         loglik: float = np.nan,
                                         BIC: float = np.nan,
                                         AIC: float = np.nan,
                                         npm: int = 0) -> FastMultLCMMResult:
    """Read a complete long parameter table using an explicit polynomial formula.

    Legacy audit tables label the time coefficients ``Time`` regardless of the
    formula's time column. Both that layout and actual-column labels are accepted,
    but mixed, missing and unknown entries fail instead of inventing estimates.
    """
    params = _read_parameter_csv(path)
    if isinstance(ng, bool) or not isinstance(ng, numbers.Integral) or ng < 1:
        raise ValueError("ng must be a positive integer")
    K = int(ng)
    if not isinstance(fixed_formula, str) or fixed_formula.count("~") != 1:
        raise ValueError("An explicit fixed_formula is required to import parameters")
    formula_outcomes, rhs = _parse_multivariate_formula(fixed_formula)
    time_col, powers = polynomial_terms(rhs)
    _, _, degree, random_slope = validate_formula(fixed_formula, None, random_formula,
        pd.DataFrame(columns=formula_outcomes+[time_col]), K)
    if outcomes is not None and list(outcomes) != formula_outcomes:
        raise ValueError("outcomes must match fixed_formula in order")
    outcomes = formula_outcomes
    used = set()

    def take(name):
        if name not in params:
            raise ValueError(f"Missing parameter {name!r}")
        used.add(name)
        return params[name]

    def labels_for(column):
        return ["intercept", column]+[f"{column}^{power}" for power in powers if power > 1]

    labels = labels_for(time_col)
    expected = {f"latent_fixef class{k+1} {label}" for k in range(K) for label in labels}
    if not expected.issubset(params) and time_col != "Time":
        labels = labels_for("Time")
    latent = np.array([[take(f"latent_fixef class{k+1} {label}") for label in labels]
                       for k in range(K)], dtype=np.float64)
    assert latent.shape == (K, degree+1)

    M = len(outcomes)
    outcome_intercepts = np.array([
        take(f"outcome_intercept {m + 1}")
        for m in range(M)
    ], dtype=np.float64)
    outcome_loadings = np.array([
        take(f"outcome_loading {m + 1}")
        for m in range(M)
    ], dtype=np.float64)
    stderr = np.array([
        take(f"stderr {m + 1}")
        for m in range(M)
    ], dtype=np.float64)
    proportions = np.array([
        take(f"proportion {k + 1}")
        for k in range(K)
    ], dtype=np.float64)
    link_params = []
    for m in range(M):
        prefix = f"link {m + 1} "
        matching = {name: value for name, value in params.items() if name.startswith(prefix)}
        if not matching:
            raise ValueError(f"Missing link parameters for outcome {m+1}")
        parsed = [re.fullmatch(r"link \d+ (linear|beta|splines|thresholds) (\w+)", name)
                  for name in matching]
        if any(match is None for match in parsed) or len({match[1] for match in parsed}) != 1:
            raise ValueError(f"Invalid or mixed link parameters for outcome {m+1}")
        link_name = parsed[0][1]
        item = {"link": link_name}
        allowed = {"linear": r"intercept|scale", "beta": r"beta[1-4]|scale",
                   "splines": r"raw_coef_\d+", "thresholds": r"first_threshold|raw_delta_\d+"}[link_name]
        for name, match in zip(matching, parsed):
            key = match[2]
            if re.fullmatch(allowed, key) is None:
                raise ValueError(f"Unsupported link parameter {name!r}")
            item[key] = take(name)
        required = {"linear": {"intercept", "scale"},
                    "beta": {"beta1", "beta2", "beta3", "beta4"},
                    "splines": {"raw_coef_0"}, "thresholds": {"first_threshold"}}[link_name]
        if not required.issubset(item):
            raise ValueError(f"Incomplete {link_name} link parameters for outcome {m+1}")
        for stem in ("raw_coef_", "raw_delta_"):
            indices = {int(key[len(stem):]) for key in item if key.startswith(stem)}
            if indices and indices != set(range(max(indices)+1)):
                raise ValueError(f"Non-contiguous {stem} parameters for outcome {m+1}")
        if any(item.get(key, 1.) <= 0 for key in ("scale", "beta4")):
            raise ValueError(f"Link scales must be positive for outcome {m+1}")
        if link_name == 'beta' and 'scale' in item and item['scale'] != item['beta4']:
            raise ValueError(f"Conflicting beta scale and beta4 for outcome {m+1}")
        link_params.append(item)

    q = 2 if random_slope else 1
    ranef_var = np.array([[take(f"ranef_var [{a+1},{b+1}]") for b in range(q)]
                         for a in range(q)], dtype=np.float64)
    if set(params) != used:
        raise ValueError(f"Unrecognized parameters: {sorted(set(params)-used)}")
    if np.any(stderr <= 0) or np.any(proportions <= 0) or not np.isclose(proportions.sum(), 1., rtol=0, atol=1e-8):
        raise ValueError("Residual scales must be positive and class proportions must be positive and sum to one")
    return FastMultLCMMResult(
        ng=K, outcomes=outcomes, loglik=float(loglik), BIC=float(BIC),
        AIC=float(AIC), npm=int(npm), conv=0, niter=0,
        latent_fixef=latent, outcome_intercepts=outcome_intercepts,
        outcome_loadings=outcome_loadings, stderr=stderr,
        link_params=link_params, ranef_var=ranef_var,
        proportions=proportions, pprob=pd.DataFrame(),
        assigned_class=np.array([], dtype=int), subject_ids=np.array([]),
        avg_postprob=np.nan, fixed_formula=fixed_formula,
        random_formula=random_formula,
    )

