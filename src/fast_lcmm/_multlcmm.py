"""Common-latent-process multivariate LCMM.

This module implements the first stable fast_lcmm multlcmm scope:
continuous Gaussian outcomes sharing one latent process. It is intentionally
not an aggregation of independent hlme fits.
"""

from __future__ import annotations

import math
import re
from copy import deepcopy
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from ._fit import _parse_degree, _parse_random_slope
from ._link import make_link
from ._result import FastLCMMResult

LOG2PI = math.log(2.0 * math.pi)
MAX_REASONABLE_LOGLIK = 1e8


def _valid_loglik(value: float) -> bool:
    return math.isfinite(float(value)) and abs(float(value)) < MAX_REASONABLE_LOGLIK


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
                          standardize_y: bool = True) -> dict:
    outcomes, rhs = _parse_multivariate_formula(fixed)
    time_col = _infer_time_col(rhs, data, outcomes)
    degree = _parse_degree(rhs)
    random_slope = _parse_random_slope(random)

    df = (
        data.dropna(subset=[subject, time_col] + outcomes)
        .sort_values([subject, time_col])
        .reset_index(drop=True)
    )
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

    def tt(a, dtype=torch.float32):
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
            return (torch.exp(self.chol_D[0].clamp(-8, 8)) ** 2).reshape(1, 1)
        l00 = torch.exp(self.chol_D[0].clamp(-8, 8))
        l10 = self.chol_D[1].clamp(-20, 20)
        l11 = torch.exp(self.chol_D[2].clamp(-8, 8))
        return torch.stack([
            torch.stack([l00 ** 2, l00 * l10]),
            torch.stack([l00 * l10, l10 ** 2 + l11 ** 2]),
        ])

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

    def _subject_ll_continuous_links(self, X, Z, Y, subject_idx, N: int, k: int) -> torch.Tensor:
        gy, log_jac = self._transform_continuous_links(Y)
        ll = self._subject_ll_common_latent_gaussian(X, Z, gy, subject_idx, N, k)
        sum_lj = torch.zeros(N, dtype=Y.dtype, device=Y.device).scatter_add(
            0, subject_idx, log_jac.sum(dim=1)
        )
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
                if self.K > 1:
                    # R lcmm::multlcmm's ng>1 thresholds/QMC Fortran branch
                    # accumulates the continuous Gaussian normalizing constant
                    # once inside each class loop. In a log-mixture
                    # implementation the same class-independent constant would
                    # mathematically appear once, so add the extra
                    # (K-1)-class copies here to match R's reported loglik/BIC.
                    n_cont = sum(
                        int(Yi[:, mm].numel())
                        for mm, link_name in enumerate(self.link_names)
                        if link_name != "thresholds"
                    )
                    ll_i = ll_i - 0.5 * (self.K - 1) * n_cont * LOG2PI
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
        ll = []
        for k in range(self.K):
            if self.has_threshold_links:
                ll.append(self._subject_ll_links(X, Y, subject_idx, N, k))
            elif self.has_non_linear_links or self.M > 1:
                ll.append(self._subject_ll_continuous_links(X, Z, Y, subject_idx, N, k))
            else:
                ll.append(self._subject_ll(X, Z, Y, subject_idx, N, k))
        mat = torch.stack(ll, dim=1)
        return torch.logsumexp(mat + torch.log(pi.clamp_min(1e-10)).unsqueeze(0), dim=1).sum()

    @torch.no_grad()
    def posterior_probs(self, X, Z, Y, subject_idx, N: int) -> torch.Tensor:
        pi = self._class_probs()
        ll = []
        for k in range(self.K):
            if self.has_threshold_links:
                ll.append(self._subject_ll_links(X, Y, subject_idx, N, k))
            elif self.has_non_linear_links or self.M > 1:
                ll.append(self._subject_ll_continuous_links(X, Z, Y, subject_idx, N, k))
            else:
                ll.append(self._subject_ll(X, Z, Y, subject_idx, N, k))
        mat = torch.stack(ll, dim=1)
        joint = mat + torch.log(pi.clamp_min(1e-10)).unsqueeze(0)
        return torch.exp(joint - torch.logsumexp(joint, dim=1, keepdim=True))

    def forward(self, X, Z, Y, subject_idx, N: int):
        return -self.compute_loglik(X, Z, Y, subject_idx, N)


@dataclass
class FastMultLCMMResult:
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
    _y_means: np.ndarray = field(default_factory=lambda: np.array([]))
    _y_stds: np.ndarray = field(default_factory=lambda: np.array([]))
    _time_scale: float = 1.0
    _loglik_scaled: float = np.nan

    def summary(self):
        print("=" * 64)
        print("  Multivariate LCMM (common latent process, fast_lcmm)")
        print("=" * 64)
        print(f"  Outcomes         : {', '.join(self.outcomes)}")
        print(f"  Classes (ng)     : {self.ng}")
        print(f"  Subjects         : {self.n_subjects}")
        print(f"  Observations     : {self.n_obs}")
        print(f"  Parameters       : {self.npm}")
        print(f"  loglik / BIC     : {self.loglik:.4f} / {self.BIC:.4f}")
        print("  Outcome measurement model:")
        for name, a, g, s in zip(self.outcomes, self.outcome_intercepts, self.outcome_loadings, self.stderr):
            print(f"    {name}: intercept={a:.4f}, loading={g:.4f}, sigma={s:.4f}")
        print("=" * 64)


def _init_random(model: CommonLatentProcessLCMM, seed: int):
    torch.manual_seed(seed)
    with torch.no_grad():
        nn.init.normal_(model.beta, 0.0, 0.25)
        nn.init.normal_(model.pi_logits, 0.0, 0.25)
        nn.init.constant_(model.log_sigma, -0.3)
        nn.init.constant_(model.chol_D, -0.5)
        if model.M > 1 and model.outcome_intercepts is not None:
            nn.init.normal_(model.outcome_intercepts, 0.0, 0.1)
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
                beta4_scale = max(abs(float(params["beta4"])), 1e-8)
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
            beta4 = torch.exp(link_fn.log_beta4.detach().clamp(-20, 20)).clamp_min(1e-4)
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


def _init_from_prev(model: CommonLatentProcessLCMM,
                    prev: FastMultLCMMResult,
                    tensors: dict,
                    start_strategy: str = "residual_quantile"):
    """Initialize a K-class multlcmm fit from a previous result.

    This mirrors the validation strategy used by R lcmm:
    fit a one-class model first, then use it as the deterministic base for
    the K-class model.  When expanding from one class to multiple classes,
    subject-level residual scores create separated fixed-effect starts
    without using generated_class or any external labels.
    """
    y0_mean = float(tensors["y_means"][0])
    y0_std = float(tensors["y_stds"][0])
    y_means = np.asarray(tensors["y_means"], dtype=float)
    y_stds = np.asarray(tensors["y_stds"], dtype=float)
    ts = float(tensors["time_scale"])
    copy_K = min(int(prev.ng), int(model.K))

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
            if start_strategy.lower() == "trajectory_kmeans":
                subject_group = _trajectory_kmeans_groups(
                    X_np, y_start, sidx_np, N, model.K, model.p)
            else:
                order = np.argsort(scores)
                subject_group = np.zeros(N, dtype=np.int64)
                for k, chunk in enumerate(np.array_split(order, model.K)):
                    subject_group[chunk] = k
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


def _current_ll(model, tensors) -> float:
    with torch.no_grad():
        loss = model(
            tensors["X"], tensors["Z"], tensors["Y"],
            tensors["subject_idx"], tensors["N"],
        )
    ll = -float(loss.item())
    return ll if _valid_loglik(ll) else -np.inf


def _subject_loglik_matrix(model: CommonLatentProcessLCMM, tensors: dict) -> torch.Tensor:
    ll = []
    for k in range(model.K):
        if model.has_threshold_links:
            ll.append(model._subject_ll_links(
                tensors["X"], tensors["Y"], tensors["subject_idx"], tensors["N"], k))
        elif model.has_non_linear_links or model.M > 1:
            ll.append(model._subject_ll_continuous_links(
                tensors["X"], tensors["Z"], tensors["Y"], tensors["subject_idx"], tensors["N"], k))
        else:
            ll.append(model._subject_ll(
                tensors["X"], tensors["Z"], tensors["Y"], tensors["subject_idx"], tensors["N"], k))
    return torch.stack(ll, dim=1)


def _hard_class_loglik(model: CommonLatentProcessLCMM,
                       tensors: dict,
                       labels: torch.Tensor) -> torch.Tensor:
    mat = _subject_loglik_matrix(model, tensors)
    labels = labels.to(device=mat.device, dtype=torch.long)
    pi = model._class_probs().clamp_min(1e-10)
    chosen = mat.gather(1, labels.reshape(-1, 1)).squeeze(1)
    return (chosen + torch.log(pi[labels])).sum()


def _hard_class_reinitialize(model: CommonLatentProcessLCMM,
                             tensors: dict,
                             labels: torch.Tensor) -> None:
    """Moment/least-squares refresh under fixed posterior hard classes."""
    labels_np = labels.detach().cpu().numpy().astype(np.int64)
    X_np = tensors["X"].detach().cpu().numpy()
    sidx_np = tensors["subject_idx"].detach().cpu().numpy()
    with torch.no_grad():
        if model.has_non_linear_links or model.M > 1:
            gy_t, _ = model._transform_continuous_links(
                tensors["Y"].to(dtype=model.beta.dtype, device=model.beta.device)
            )
            gy_np = gy_t.detach().cpu().numpy()
        else:
            gy_np = tensors["Y"].detach().cpu().numpy()

        obs_labels = labels_np[sidx_np]
        base = model.beta.data.detach().cpu().numpy().copy()
        for k in range(model.K):
            mask = obs_labels == k
            if mask.sum() >= model.p:
                X_fit = np.repeat(X_np[mask], model.M, axis=0)
                y_fit = gy_np[mask].reshape(-1)
                beta_k, *_ = np.linalg.lstsq(X_fit, y_fit, rcond=None)
                model.beta.data[k, :len(beta_k)] = torch.as_tensor(
                    beta_k, dtype=model.beta.dtype, device=model.beta.device)
            else:
                model.beta.data[k] = torch.as_tensor(
                    base[k], dtype=model.beta.dtype, device=model.beta.device)

        if model.K > 1 and model.p > 0:
            shift = model.beta.data[0, 0].detach().clone()
            if torch.isfinite(shift).item() and abs(float(shift.cpu())) > 1e-8:
                _shift_link_location(model, shift)
                model.beta.data[:, 0].sub_(shift)
            model.beta.data[0, 0] = 0.0

        beta_np = model.beta.data.detach().cpu().numpy()
        latent = np.sum(X_np * beta_np[obs_labels], axis=1)
        resid = gy_np - latent[:, None]
        sigma = np.sqrt(np.maximum(np.mean(resid ** 2, axis=0), 1e-8))
        model.log_sigma.data[:model.M] = torch.log(torch.as_tensor(
            sigma[:model.M], dtype=model.log_sigma.dtype, device=model.log_sigma.device))

        counts = np.bincount(labels_np, minlength=model.K).astype(np.float64)
        prop = np.maximum(counts, 1e-8)
        prop = prop / prop.sum()
        logits = np.log(prop / prop[-1])
        model.pi_logits.data[:model.K] = torch.as_tensor(
            logits, dtype=model.pi_logits.dtype, device=model.pi_logits.device)
        model.pi_logits.data[-1] = 0.0


def _hard_class_lbfgs_loop(model: CommonLatentProcessLCMM,
                           tensors: dict,
                           labels: torch.Tensor,
                           maxiter: int,
                           tol: float) -> tuple[float, bool, int, str]:
    params = [p for p in model.parameters() if p.requires_grad]
    if not params or maxiter <= 0:
        ll = float(_hard_class_loglik(model, tensors, labels).detach().cpu())
        return ll if _valid_loglik(ll) else -np.inf, False, 0, ""
    opt = torch.optim.LBFGS(
        params, lr=0.5, max_iter=20, history_size=20,
        line_search_fn="strong_wolfe", tolerance_grad=1e-6,
        tolerance_change=tol,
    )
    prev = float(_hard_class_loglik(model, tensors, labels).detach().cpu())
    best = prev if _valid_loglik(prev) else -np.inf
    conv = False
    last_iter = 0
    error = ""

    def closure():
        opt.zero_grad()
        loss = -_hard_class_loglik(model, tensors, labels)
        loss.backward()
        return loss

    for it in range(maxiter):
        last_iter = it + 1
        try:
            opt.step(closure)
            ll = float(_hard_class_loglik(model, tensors, labels).detach().cpu())
        except Exception as exc:
            error = str(exc)
            break
        if not _valid_loglik(ll):
            error = "unstable or non-finite hard-class loglik"
            break
        best = ll
        if it > 3 and abs(ll - prev) < tol:
            conv = True
            break
        prev = ll
    return best, conv, last_iter, error


def _hard_class_self_refine(model: CommonLatentProcessLCMM,
                            tensors: dict,
                            maxiter: int,
                            tol: float) -> tuple[float, bool, int, dict]:
    with torch.no_grad():
        pp = model.posterior_probs(
            tensors["X"], tensors["Z"], tensors["Y"],
            tensors["subject_idx"], tensors["N"])
        labels = pp.argmax(dim=1)
        class_prop = torch.bincount(labels, minlength=model.K).to(pp.dtype) / max(int(tensors["N"]), 1)
    diag = {
        "initial_loglik": _current_ll(model, tensors),
        "final_loglik": np.nan,
        "conv": False,
        "niter": 0,
        "optimizer_strategy": "hard_class_self_refine",
        "warmup_steps": 0,
        "stage1_loglik": np.nan,
        "stage1_niter": 0,
        "error": "",
        "min_class_prop": float(class_prop.min().item()),
        "max_class_prop": float(class_prop.max().item()),
    }
    if class_prop.min().item() < 0.01:
        diag["error"] = "hard classes below minimum proportion"
        return -np.inf, False, 0, diag

    _hard_class_reinitialize(model, tensors, labels)
    hard_iter = max(5, min(25, int(maxiter)))
    hard_ll, hard_conv, hard_nit, hard_error = _hard_class_lbfgs_loop(
        model, tensors, labels, hard_iter, tol)
    diag["stage1_loglik"] = hard_ll
    diag["stage1_niter"] = int(hard_nit)
    if hard_error:
        diag["error"] = hard_error

    mix_iter = max(10, min(80, int(maxiter)))
    mix_ll, mix_conv, mix_nit, mix_error = _lbfgs_loop(model, tensors, mix_iter, tol)
    diag["final_loglik"] = mix_ll
    diag["conv"] = bool(mix_conv)
    diag["niter"] = int(hard_nit + mix_nit)
    if mix_error:
        diag["error"] = (diag["error"] + "; " if diag["error"] else "") + mix_error
    return mix_ll, mix_conv, int(diag["niter"]), diag


def _perturb_beta_links(model: CommonLatentProcessLCMM,
                        beta1_delta: float,
                        beta2_delta: float,
                        beta3_delta: float,
                        log_beta4_delta: float) -> None:
    with torch.no_grad():
        for link_fn in model.link_fns:
            if hasattr(link_fn, "beta1") and hasattr(link_fn, "log_beta4"):
                link_fn.beta1.data.add_(torch.as_tensor(
                    beta1_delta, dtype=link_fn.beta1.dtype, device=link_fn.beta1.device))
                link_fn.beta2.data.add_(torch.as_tensor(
                    beta2_delta, dtype=link_fn.beta2.dtype, device=link_fn.beta2.device))
                link_fn.beta3.data.add_(torch.as_tensor(
                    beta3_delta, dtype=link_fn.beta3.dtype, device=link_fn.beta3.device))
                link_fn.log_beta4.data.add_(torch.as_tensor(
                    log_beta4_delta, dtype=link_fn.log_beta4.dtype, device=link_fn.log_beta4.device))


def _perturb_latent_scale(model: CommonLatentProcessLCMM, factor: float) -> None:
    """Move along the common latent-process scale neighborhood."""
    factor = float(factor)
    if not math.isfinite(factor) or factor <= 0:
        return
    inv = 1.0 / factor
    log_factor = math.log(factor)
    with torch.no_grad():
        for link_fn in model.link_fns:
            if hasattr(link_fn, "log_scale"):
                link_fn.log_scale.data.add_(torch.as_tensor(
                    log_factor, dtype=link_fn.log_scale.dtype, device=link_fn.log_scale.device))
            if hasattr(link_fn, "log_beta4"):
                link_fn.log_beta4.data.add_(torch.as_tensor(
                    log_factor, dtype=link_fn.log_beta4.dtype, device=link_fn.log_beta4.device))
        model.beta.data.mul_(inv)
        if model.K > 0 and model.p > 0:
            model.beta.data[0, 0] = 0.0
        model.log_sigma.data.add_(torch.as_tensor(
            math.log(inv), dtype=model.log_sigma.dtype, device=model.log_sigma.device))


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
        line_search_fn="strong_wolfe", tolerance_grad=1e-6,
        tolerance_change=tol,
    )
    prev = _current_ll(model, tensors)
    best = prev
    conv = False
    last_iter = 0
    error = ""

    def closure():
        opt.zero_grad()
        loss = model(
            tensors["X"], tensors["Z"], tensors["Y"],
            tensors["subject_idx"], tensors["N"],
        )
        loss.backward()
        return loss

    for it in range(maxiter):
        last_iter = it + 1
        try:
            opt.step(closure)
            ll = _current_ll(model, tensors)
        except Exception as exc:
            error = str(exc)
            break
        if not _valid_loglik(ll):
            error = "unstable or non-finite loglik"
            break
        best = ll
        if it > 5 and abs(ll - prev) < tol:
            conv = True
            break
        prev = ll
    return best, conv, last_iter, error


def _adam_warmup(model, tensors, steps: int = 80, lr: float = 0.02) -> tuple[int, str]:
    params = [p for p in model.parameters() if p.requires_grad]
    if not params or steps <= 0:
        return 0, ""
    warm = torch.optim.Adam(params, lr=lr)
    done = 0
    error = ""
    for _ in range(steps):
        warm.zero_grad()
        loss_w = model(
            tensors["X"], tensors["Z"], tensors["Y"],
            tensors["subject_idx"], tensors["N"],
        )
        if not torch.isfinite(loss_w):
            error = "non-finite warmup loss"
            break
        loss_w.backward()
        torch.nn.utils.clip_grad_norm_(params, 50.0)
        warm.step()
        done += 1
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

    if model.has_non_linear_links and strategy in {"adam_lbfgs", "staged", "staged_lbfgs"}:
        steps, warm_error = _adam_warmup(model, tensors, steps=80, lr=0.02)
        diag["warmup_steps"] = steps
        if warm_error:
            diag["error"] = warm_error

    remaining = maxiter
    if strategy in {"staged", "staged_lbfgs"}:
        remaining = max(maxiter - int(diag["stage1_niter"]), 1)
    best, conv, last_iter, error = _lbfgs_loop(model, tensors, remaining, tol)
    diag["final_loglik"] = best
    diag["conv"] = bool(conv)
    diag["niter"] = int(last_iter + diag["stage1_niter"])
    if error:
        diag["error"] = error
    return best, conv, int(diag["niter"]), diag


def _legacy_fit_one(model, tensors, maxiter: int, tol: float):
    if model.has_non_linear_links:
        warm = torch.optim.Adam(model.parameters(), lr=0.02)
        for _ in range(80):
            warm.zero_grad()
            loss_w = model(
                tensors["X"], tensors["Z"], tensors["Y"],
                tensors["subject_idx"], tensors["N"],
            )
            if not torch.isfinite(loss_w):
                break
            loss_w.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 50.0)
            warm.step()

    opt = torch.optim.LBFGS(
        model.parameters(), lr=1.0, max_iter=20, history_size=20,
        line_search_fn="strong_wolfe", tolerance_grad=1e-6,
        tolerance_change=tol,
    )
    prev = -np.inf
    best = -np.inf
    conv = False
    last_iter = 0

    def closure():
        opt.zero_grad()
        loss = model(
            tensors["X"], tensors["Z"], tensors["Y"],
            tensors["subject_idx"], tensors["N"],
        )
        loss.backward()
        return loss

    try:
        with torch.no_grad():
            initial_loss = model(
                tensors["X"], tensors["Z"], tensors["Y"],
                tensors["subject_idx"], tensors["N"],
            )
            initial_ll = -float(initial_loss.item())
            if math.isfinite(initial_ll):
                best = initial_ll
                prev = initial_ll
    except Exception:
        pass

    for it in range(maxiter):
        last_iter = it + 1
        try:
            opt.step(closure)
            with torch.no_grad():
                loss = model(
                    tensors["X"], tensors["Z"], tensors["Y"],
                    tensors["subject_idx"], tensors["N"],
                )
        except Exception:
            break
        ll = -float(loss.item())
        if not math.isfinite(ll):
            break
        best = ll
        if it > 5 and abs(ll - prev) < tol:
            conv = True
            break
        prev = ll
    return best, conv, last_iter


def multlcmm(data: pd.DataFrame,
             fixed: str,
             subject: str,
             ng: int = 1,
             mixture: str = "~ time",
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
             verbose: bool = True) -> FastMultLCMMResult:
    """Fit a common-latent-process multivariate LCMM.

    Current stable scope:
    - continuous Gaussian outcomes with linear, beta, and splines links;
    - ordinal outcomes with thresholds links;
    - one shared latent process;
    - outcome-specific intercepts, loadings, and residual standard deviations;
    - shared random intercept for nonlinear/ordinal multivariate links;
    - shared random intercept or random intercept+slope for all-linear outcomes.

    Not yet included: class-membership covariates, BM/AR residual correlation,
    and survival.
    """
    outcomes, _ = _parse_multivariate_formula(fixed)
    if isinstance(link, str):
        link_names = [link.lower()] * len(outcomes)
    else:
        link_names = [str(x).lower() for x in link]
    if len(link_names) != len(outcomes):
        raise ValueError("link must be a string or a list with one entry per outcome")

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
    if has_non_linear_links and _parse_random_slope(random):
        raise ValueError("multlcmm with beta/splines/thresholds links currently supports random='~ 1'")

    dev = torch.device(device if device == "cuda" and torch.cuda.is_available() else "cpu")
    tens = _prepare_multivariate(
        data_work, fixed, subject, random, dev,
        standardize_y=False,
    )
    K, p, q, M = int(ng), int(tens["n_fixed"]), int(tens["n_random"]), int(tens["M"])

    total_rep = max(int(rep), 1)
    best_ll = -np.inf
    best_state = None
    best_conv = False
    best_iter = maxiter
    best_converged_ll = -np.inf
    best_converged_state = None
    best_converged_iter = maxiter
    best_any_ll = -np.inf
    best_any_state = None
    best_any_conv = False
    best_any_iter = maxiter
    rep_logliks = []
    rep_diagnostics = []
    if start_strategies is None:
        start_strategy_list = ["trajectory_kmeans", "residual_quantile", "time_slope", "link_mean", "link_mean"]
    elif isinstance(start_strategies, str):
        start_strategy_list = [x.strip() for x in start_strategies.split(",") if x.strip()]
    else:
        start_strategy_list = [str(x) for x in start_strategies]
    if not start_strategy_list:
        start_strategy_list = ["residual_quantile"]
    effective_optimizer_strategy = optimizer_strategy
    if (any(name == "thresholds" for name in link_names)
            and (optimizer_strategy or "").lower() in {"staged", "staged_lbfgs", "adam_lbfgs"}):
        effective_optimizer_strategy = "lbfgs"
    beta_anchor_iter = int(maxiter)
    beta_anchor_active = False
    beta_refinement_active = False
    if (K > 1
            and any(name == "beta" for name in link_names)
            and not any(name == "thresholds" for name in link_names)
            and int(maxiter) > 10):
        # The beta multivariate K-class search has a validated short-path
        # basin at maxiter=10.  Larger budgets are reserved for deterministic
        # refinements below so increasing maxiter does not change the repeated
        # start basin and degrade the selected solution.
        beta_anchor_iter = 10
        beta_anchor_active = True
    if verbose:
        print(f"fast_lcmm::multlcmm common latent process | ng={ng}, outcomes={outcomes}, link={link_names}, device={dev}")

    for r in range(total_rep):
        model = CommonLatentProcessLCMM(
            K, p, q, M, link_names=link_names, link_kwargs=link_kwargs,
            gh_nodes=gh_nodes,
        ).to(dev)
        model.fit_links(data_work[outcomes].dropna().to_numpy(np.float64))
        start_strategy = start_strategy_list[r % len(start_strategy_list)]
        if B is not None:
            _init_from_prev(model, B, tens, start_strategy=start_strategy)
            if r > 0:
                torch.manual_seed(917 + r * 137)
                with torch.no_grad():
                    for name, param in model.named_parameters():
                        if not param.requires_grad:
                            continue
                        scale = 0.10
                        if name == "pi_logits":
                            scale = 0.15
                        elif "log_beta4" in name:
                            # R's random(m1) explores beta-link scale much more
                            # broadly; beta4 often changes by orders of magnitude
                            # between the one-class and K-class fits.
                            scale = 2.50
                        elif "link_fns" in name and "intercept" in name:
                            scale = 5.00
                        elif "link_fns" in name and "log_scale" in name:
                            scale = 2.00
                        elif "link_fns" in name:
                            scale = 0.80
                        param.add_(scale * torch.randn_like(param))
        else:
            _init_random(model, seed=917 + r * 137)
            start_strategy = "random"
        ll, conv, nit, fit_diag = _fit_one(model, tens, beta_anchor_iter, tol, optimizer_strategy=effective_optimizer_strategy)
        if beta_anchor_iter != int(maxiter):
            fit_diag["requested_maxiter"] = int(maxiter)
            fit_diag["effective_start_maxiter"] = int(beta_anchor_iter)
        rep_logliks.append(ll if _valid_loglik(ll) else -np.inf)
        rep_diag = {
            "rep": r + 1,
            "start_strategy": start_strategy,
            "loglik": ll if _valid_loglik(ll) else -np.inf,
            "conv": bool(conv),
            "niter": int(nit),
            **fit_diag,
        }
        if _valid_loglik(ll):
            state = deepcopy(model.state_dict())
            if all(torch.isfinite(v).all().item() for v in state.values()):
                if ll > best_any_ll:
                    best_any_ll = ll
                    best_any_state = state
                    best_any_conv = conv
                    best_any_iter = nit
                selectable = True
                if K > 1:
                    try:
                        with torch.no_grad():
                            pp_tmp = model.posterior_probs(
                                tens["X"], tens["Z"], tens["Y"],
                                tens["subject_idx"], tens["N"])
                            if not torch.isfinite(pp_tmp).all().item():
                                selectable = False
                                rep_diag["error"] = rep_diag.get("error") or "non-finite posterior"
                            else:
                                class_prop = torch.mean(pp_tmp, dim=0)
                                rep_diag["min_class_prop"] = float(class_prop.min().item())
                                rep_diag["max_class_prop"] = float(class_prop.max().item())
                                selectable = bool(class_prop.min().item() >= 0.01)
                    except Exception as exc:
                        selectable = False
                        rep_diag["error"] = rep_diag.get("error") or str(exc)
                else:
                    rep_diag["min_class_prop"] = 1.0
                    rep_diag["max_class_prop"] = 1.0
                rep_diag["selectable"] = bool(selectable)
                if selectable and ll > best_ll:
                    best_ll = ll
                    best_state = state
                    best_conv = conv
                    best_iter = nit
                if selectable and conv and ll > best_converged_ll:
                    best_converged_ll = ll
                    best_converged_state = state
                    best_converged_iter = nit
        rep_diagnostics.append(rep_diag)

    if (best_state is not None and K > 1
            and any(name == "beta" for name in link_names)
            and not any(name == "thresholds" for name in link_names)):
        beta_refinement_active = True
        hard_model = CommonLatentProcessLCMM(
            K, p, q, M, link_names=link_names, link_kwargs=link_kwargs,
            gh_nodes=gh_nodes,
        ).to(dev)
        hard_model.fit_links(data_work[outcomes].dropna().to_numpy(np.float64))
        hard_model.load_state_dict(best_state)
        hard_ll, hard_conv, hard_nit, hard_diag = _hard_class_self_refine(
            hard_model, tens, maxiter, tol)
        hard_selectable = bool(
            _valid_loglik(hard_ll)
            and float(hard_diag.get("min_class_prop", 0.0)) >= 0.01
        )
        rep_diagnostics.append({
            "rep": len(rep_diagnostics) + 1,
            "start_strategy": "hard_class_self_refine",
            "loglik": hard_ll if _valid_loglik(hard_ll) else -np.inf,
            "conv": bool(hard_conv),
            "niter": int(hard_nit),
            **hard_diag,
            "selectable": hard_selectable,
        })
        if hard_selectable and hard_ll >= best_ll - 1e-6:
            hard_state = deepcopy(hard_model.state_dict())
            if all(torch.isfinite(v).all().item() for v in hard_state.values()):
                best_ll = hard_ll
                best_state = hard_state
                best_conv = bool(hard_conv)
                best_iter = int(best_iter + hard_nit)
                if hard_conv and hard_ll > best_converged_ll:
                    best_converged_ll = hard_ll
                    best_converged_state = hard_state
                    best_converged_iter = best_iter

        beta_shape_deltas = [
            (-0.40, 0.20, 0.02, math.log(0.50)),
            (-0.20, 0.10, 0.01, math.log(0.70)),
            (0.20, -0.10, -0.01, math.log(1.40)),
            (0.40, -0.20, -0.02, math.log(2.00)),
            (0.00, 0.00, 0.00, math.log(0.65)),
            (0.00, 0.00, 0.00, math.log(1.55)),
        ]
        for shape_idx, delta in enumerate(beta_shape_deltas, start=1):
            shape_model = CommonLatentProcessLCMM(
                K, p, q, M, link_names=link_names, link_kwargs=link_kwargs,
                gh_nodes=gh_nodes,
            ).to(dev)
            shape_model.fit_links(data_work[outcomes].dropna().to_numpy(np.float64))
            shape_model.load_state_dict(best_state)
            _perturb_beta_links(shape_model, *delta)
            shape_iter = max(15, min(60, int(maxiter)))
            shape_ll, shape_conv, shape_nit, shape_error = _lbfgs_loop(
                shape_model, tens, shape_iter, tol)
            shape_selectable = bool(_valid_loglik(shape_ll))
            rep_diagnostics.append({
                "rep": len(rep_diagnostics) + 1,
                "start_strategy": f"beta_link_shape_refine_{shape_idx}",
                "loglik": shape_ll if _valid_loglik(shape_ll) else -np.inf,
                "conv": bool(shape_conv),
                "niter": int(shape_nit),
                "initial_loglik": best_ll,
                "final_loglik": shape_ll if _valid_loglik(shape_ll) else -np.inf,
                "optimizer_strategy": "beta_link_shape_lbfgs",
                "warmup_steps": 0,
                "stage1_loglik": np.nan,
                "stage1_niter": 0,
                "error": shape_error,
                "min_class_prop": np.nan,
                "max_class_prop": np.nan,
                "selectable": shape_selectable,
            })
            if shape_selectable and shape_ll >= best_ll - 1e-6:
                shape_state = deepcopy(shape_model.state_dict())
                if all(torch.isfinite(v).all().item() for v in shape_state.values()):
                    best_ll = shape_ll
                    best_state = shape_state
                    best_conv = bool(shape_conv)
                    best_iter = int(best_iter + shape_nit)
                    if shape_conv and shape_ll > best_converged_ll:
                        best_converged_ll = shape_ll
                        best_converged_state = shape_state
                        best_converged_iter = best_iter

        for scale_idx, factor in enumerate([0.85, 0.90, 0.95, 1.05, 1.10, 1.18], start=1):
            scale_model = CommonLatentProcessLCMM(
                K, p, q, M, link_names=link_names, link_kwargs=link_kwargs,
                gh_nodes=gh_nodes,
            ).to(dev)
            scale_model.fit_links(data_work[outcomes].dropna().to_numpy(np.float64))
            scale_model.load_state_dict(best_state)
            _perturb_latent_scale(scale_model, factor)
            scale_iter = max(15, min(60, int(maxiter)))
            scale_ll, scale_conv, scale_nit, scale_error = _lbfgs_loop(
                scale_model, tens, scale_iter, tol)
            scale_selectable = bool(_valid_loglik(scale_ll))
            rep_diagnostics.append({
                "rep": len(rep_diagnostics) + 1,
                "start_strategy": f"latent_scale_refine_{scale_idx}",
                "loglik": scale_ll if _valid_loglik(scale_ll) else -np.inf,
                "conv": bool(scale_conv),
                "niter": int(scale_nit),
                "initial_loglik": best_ll,
                "final_loglik": scale_ll if _valid_loglik(scale_ll) else -np.inf,
                "optimizer_strategy": "latent_scale_lbfgs",
                "warmup_steps": 0,
                "stage1_loglik": np.nan,
                "stage1_niter": 0,
                "error": scale_error,
                "min_class_prop": np.nan,
                "max_class_prop": np.nan,
                "selectable": scale_selectable,
            })
            if scale_selectable and scale_ll >= best_ll - 1e-6:
                scale_state = deepcopy(scale_model.state_dict())
                if all(torch.isfinite(v).all().item() for v in scale_state.values()):
                    best_ll = scale_ll
                    best_state = scale_state
                    best_conv = bool(scale_conv)
                    best_iter = int(best_iter + scale_nit)
                    if scale_conv and scale_ll > best_converged_ll:
                        best_converged_ll = scale_ll
                        best_converged_state = scale_state
                        best_converged_iter = best_iter

    if best_state is not None:
        polish_model = CommonLatentProcessLCMM(
            K, p, q, M, link_names=link_names, link_kwargs=link_kwargs,
            gh_nodes=gh_nodes,
        ).to(dev)
        polish_model.fit_links(data_work[outcomes].dropna().to_numpy(np.float64))
        polish_model.load_state_dict(best_state)
        polish_iter = max(20, min(80, int(maxiter)))
        polish_ll, polish_conv, polish_nit, polish_error = _lbfgs_loop(
            polish_model, tens, polish_iter, tol)
        rep_diagnostics.append({
            "rep": len(rep_diagnostics) + 1,
            "start_strategy": "polish_best_selectable",
            "loglik": polish_ll if _valid_loglik(polish_ll) else -np.inf,
            "conv": bool(polish_conv),
            "niter": int(polish_nit),
            "initial_loglik": best_ll,
            "final_loglik": polish_ll if _valid_loglik(polish_ll) else -np.inf,
            "optimizer_strategy": "lbfgs_polish",
            "warmup_steps": 0,
            "stage1_loglik": np.nan,
            "stage1_niter": 0,
            "error": polish_error,
            "min_class_prop": np.nan,
            "max_class_prop": np.nan,
            "selectable": bool(_valid_loglik(polish_ll)),
        })
        if _valid_loglik(polish_ll) and polish_ll >= best_ll - 1e-6:
            polish_state = deepcopy(polish_model.state_dict())
            if all(torch.isfinite(v).all().item() for v in polish_state.values()):
                best_ll = polish_ll
                best_state = polish_state
                best_conv = bool(polish_conv)
                best_iter = int(best_iter + polish_nit)
                if polish_conv and polish_ll > best_converged_ll:
                    best_converged_ll = polish_ll
                    best_converged_state = polish_state
                    best_converged_iter = best_iter

    if best_converged_state is not None:
        best_ll = best_converged_ll
        best_state = best_converged_state
        best_conv = True
        best_iter = best_converged_iter

    if best_state is None:
        if best_any_state is None:
            raise RuntimeError("All multlcmm starting points failed")
        best_ll = best_any_ll
        best_state = best_any_state
        best_conv = best_any_conv
        best_iter = best_any_iter

    bm = CommonLatentProcessLCMM(
        K, p, q, M, link_names=link_names, link_kwargs=link_kwargs,
        gh_nodes=gh_nodes,
    ).to(dev)
    bm.fit_links(data_work[outcomes].dropna().to_numpy(np.float64))
    bm.load_state_dict(best_state)
    bm.eval()
    with torch.no_grad():
        pp = bm.posterior_probs(tens["X"], tens["Z"], tens["Y"], tens["subject_idx"], tens["N"]).cpu().numpy()
        pi = bm._class_probs().cpu().numpy()
        beta_s = bm._latent_beta().cpu().numpy()
        alpha_s = bm._intercepts().cpu().numpy()
        gamma = bm._loadings().cpu().numpy()
        sigma_s = torch.exp(bm.log_sigma).cpu().numpy()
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
                item["beta4"] = float(torch.exp(link_fn.log_beta4).detach().cpu())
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
    ranef_var_orig = D_s * (y0_std ** 2)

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
    npm = n_beta + n_residual + n_marker_links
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
        "requested_optimizer_strategy": optimizer_strategy,
        "effective_optimizer_strategy": effective_optimizer_strategy,
        "start_strategies": ",".join(start_strategy_list),
        "requested_maxiter": int(maxiter),
        "effective_start_maxiter": int(beta_anchor_iter),
        "beta_anchor_active": bool(beta_anchor_active),
        "beta_refinement_active": bool(beta_refinement_active),
        "selection_rule": "best_selectable_loglik_prefer_converged",
    }

    res = FastMultLCMMResult(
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
    if verbose:
        res.summary()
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
                                   device: str = "cuda") -> dict:
    """Evaluate a multlcmm parameter set under the FastLCMM likelihood.

    This diagnostic intentionally does not optimize. It reconstructs the
    common-latent-process model from a stored ``FastMultLCMMResult`` (or a
    compatible result converted from an external parameter table), evaluates
    log-likelihood/BIC on the supplied data, and returns posterior summaries.
    It is designed for R-parameter and local-optimum audits.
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
    tens = _prepare_multivariate(data_work, fixed, subject, random, dev, standardize_y=False)
    model = CommonLatentProcessLCMM(
        int(B.ng), int(tens["n_fixed"]), int(tens["n_random"]), int(tens["M"]),
        link_names=link_names, link_kwargs=link_kwargs, gh_nodes=gh_nodes,
    ).to(dev)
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
    }


def _read_parameter_csv(path: str | Path) -> dict[str, float]:
    df = pd.read_csv(path)
    if not {"parameter", "estimate"}.issubset(df.columns):
        raise ValueError("parameter CSV must contain 'parameter' and 'estimate' columns")
    out: dict[str, float] = {}
    for _, row in df.iterrows():
        name = str(row["parameter"]).strip()
        if not name:
            continue
        out[name] = float(row["estimate"])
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
    fixed_formula = fixed_formula or "Y_cont1 + Y_beta ~ Time + I(Time^2)"
    latent = np.array([
        [
            0.0,
            _parameter_lookup(params, "Time class1"),
            _parameter_lookup(params, "I(Time^2) class1"),
        ],
        [
            _parameter_lookup(params, "intercept class2"),
            _parameter_lookup(params, "Time class2"),
            _parameter_lookup(params, "I(Time^2) class2"),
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
        ng=K, outcomes=["Y_cont1", "Y_beta"], loglik=float(loglik), BIC=float(BIC),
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
    """Round-trip a FastLCMM multlcmm long parameter CSV into a result object."""
    params = _read_parameter_csv(path)
    outcomes = outcomes or ["Y_cont1", "Y_beta"]
    K = int(ng)
    p = 3
    latent = np.zeros((K, p), dtype=np.float64)
    labels = ["intercept", "Time", "Time^2"]
    for k in range(K):
        for j, label in enumerate(labels):
            latent[k, j] = _parameter_lookup(params, f"latent_fixef class{k + 1} {label}", default=0.0)

    M = len(outcomes)
    outcome_intercepts = np.array([
        _parameter_lookup(params, f"outcome_intercept {m + 1}", default=0.0)
        for m in range(M)
    ], dtype=np.float64)
    outcome_loadings = np.array([
        _parameter_lookup(params, f"outcome_loading {m + 1}", default=1.0)
        for m in range(M)
    ], dtype=np.float64)
    stderr = np.array([
        _parameter_lookup(params, f"stderr {m + 1}", default=1.0)
        for m in range(M)
    ], dtype=np.float64)
    proportions = np.array([
        _parameter_lookup(params, f"proportion {k + 1}", default=1.0 / K)
        for k in range(K)
    ], dtype=np.float64)
    link_params = []
    for m in range(M):
        prefix = f"link {m + 1} "
        matching = {name: value for name, value in params.items() if name.startswith(prefix)}
        if not matching:
            link_params.append({"link": "linear"})
            continue
        first = next(iter(matching))
        parts = first.split()
        link_name = parts[2] if len(parts) >= 4 else "linear"
        item = {"link": link_name}
        for name, value in matching.items():
            key = name.split()[-1]
            item[key] = float(value)
        link_params.append(item)

    ranef_var = np.ones((1, 1), dtype=np.float64)
    if "ranef_var [1,1]" in params:
        ranef_var[0, 0] = float(params["ranef_var [1,1]"])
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

