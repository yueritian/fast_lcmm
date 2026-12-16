"""Core PyTorch modules for Gaussian latent class mixed models."""

import math
import torch
import torch.nn as nn
import numpy as np
from typing import Optional


# Internal implementation note
LOG2PI = math.log(2 * math.pi)   # log(2pi) ~= 1.8379


# Internal implementation note

def _scatter_sum(src: torch.Tensor,
                 idx: torch.Tensor,
                 N: int) -> torch.Tensor:
    """Sum observation-level values by subject index on the active device."""
    return torch.zeros(N, dtype=src.dtype, device=src.device
                       ).scatter_add(0, idx, src)


def _inv2x2(A: torch.Tensor) -> torch.Tensor:
    """Invert a batch of 2x2 symmetric matrices."""
    a = A[:, 0, 0]
    b = A[:, 0, 1]
    c = A[:, 1, 1]
    det = a * c - b * b + 1e-10          # Internal implementation note
    inv = torch.stack([
        torch.stack([ c, -b], dim=1),
        torch.stack([-b,  a], dim=1),
    ], dim=1) / det.unsqueeze(1).unsqueeze(2)
    return inv                            # [N, 2, 2]


# ===========================================================
# Internal implementation note
# ===========================================================

class FastLCMM(nn.Module):
    """PyTorch module for Gaussian latent class mixed models."""

    def __init__(self, K: int, p: int,
                 q: int = 1,
                 nwg: bool = True,
                 idiag: bool = False,
                 n_classmb: int = 0,
                 cor: str | None = None):
        super().__init__()
        self.K = K
        self.p = p
        self.q = q
        self.nwg = nwg
        self.idiag = idiag
        self.n_classmb = n_classmb
        self.cor = None if cor in (None, "", False) else str(cor).upper()

        # Internal implementation note
        if n_classmb == 0:
            # Internal implementation note
            self.pi_logits = nn.Parameter(torch.zeros(K))
        else:
            # Internal implementation note
            # [K-1, n_classmb]
            self.classmb_w = nn.Parameter(
                torch.zeros(K - 1, n_classmb))

        # Internal implementation note
        self.beta = nn.Parameter(torch.zeros(K, p))

        # Internal implementation note
        # Internal implementation note
        self.log_sigma = nn.Parameter(torch.zeros(1))

        # Internal implementation note
        # Internal implementation note
        # Internal implementation note
        n_chol = q if idiag else q * (q + 1) // 2
        self.chol_D = nn.Parameter(torch.zeros(1, n_chol))
        if self.nwg and self.K > 1:
            # R lcmm::hlme(nwg=TRUE) uses class-specific proportional
            # multipliers for the random-effect covariance matrix. The last
            # class multiplier is fixed to one for identifiability.
            self.log_nwg = nn.Parameter(torch.zeros(K - 1))
        else:
            self.register_parameter("log_nwg", None)

        if self.cor == "BM":
            self.log_cor_sigma = nn.Parameter(torch.tensor(-2.0))
        elif self.cor == "AR":
            self.log_cor_sigma = nn.Parameter(torch.tensor(-2.0))
            self.log_ar_rho = nn.Parameter(torch.tensor(0.0))
        elif self.cor is not None:
            raise ValueError("cor must be None, 'BM', or 'AR'")

    # Internal implementation note

    def _latent_beta(self) -> torch.Tensor:
        return self.beta

    def numerical_guard_reasons(self):
        """A clipped coordinate must not certify unconstrained stationarity."""
        reasons = []
        with torch.no_grad():
            if self.chol_D.requires_grad:
                diagonal = self.chol_D[0] if self.idiag or self.q == 1 else self.chol_D[0, [0, 2]]
                if bool((diagonal.abs() >= 8).any()): reasons.append('random_scale_guard')
                if self.q == 2 and not self.idiag and bool(self.chol_D[0, 1].abs() >= 20):
                    reasons.append('random_covariance_guard')
            if self.log_nwg is not None and self.log_nwg.requires_grad and bool((self.log_nwg.abs() >= 8).any()):
                reasons.append('class_variance_guard')
            if self.cor and bool(self.log_cor_sigma.abs() >= 8): reasons.append('correlation_scale_guard')
            if self.n_classmb == 0 and self.K > 1 and bool((self.pi_logits.softmax(0) <= 1e-10).any()):
                reasons.append('class_prior_floor')
        return reasons

    def _sigma2(self, k: int) -> torch.Tensor:
        """Common residual variance sigma^2, matching R hlme."""
        return torch.exp(self.log_sigma[0]) ** 2

    def _nwg_scale(self, k: int) -> torch.Tensor:
        """Class-specific random-effect covariance scale for nwg=TRUE."""
        if self.log_nwg is None or k >= self.K - 1:
            return torch.ones((), dtype=self.chol_D.dtype, device=self.chol_D.device)
        return torch.exp(self.log_nwg[k].clamp(-8, 8))

    def _d2(self, k: int) -> torch.Tensor:
        """Common random-intercept variance d^2, matching R hlme."""
        base = torch.exp(self.chol_D[0, 0].clamp(-8, 8)) ** 2
        return base * self._nwg_scale(k)

    def _D2x2(self, k: int) -> torch.Tensor:
        """Return the class-specific random-effect covariance matrix."""
        if self.idiag:
            # Internal implementation note
            d00 = torch.exp(self.chol_D[0, 0].clamp(-8, 8)) ** 2
            d11 = torch.exp(self.chol_D[0, 1].clamp(-8, 8)) ** 2
            z   = torch.zeros_like(d00)
            return torch.stack([torch.stack([d00, z]),
                                 torch.stack([z, d11])]) * self._nwg_scale(k)
        l00 = torch.exp(self.chol_D[0, 0].clamp(-8, 8))
        l10 = self.chol_D[0, 1].clamp(-20, 20)
        l11 = torch.exp(self.chol_D[0, 2].clamp(-8, 8))
        # L = [[l00, 0], [l10, l11]]
        # D = [[l00^2, l00*l10], [l00*l10, l10^2+l11^2]]
        d00 = l00 ** 2
        d01 = l00 * l10
        d11 = l10 ** 2 + l11 ** 2
        return torch.stack([
            torch.stack([d00, d01]),
            torch.stack([d01, d11]),
        ]) * self._nwg_scale(k)  # [2, 2]

    def _pi(self, N: int,
            W: Optional[torch.Tensor],
            device: torch.device) -> torch.Tensor:
        """Return class probabilities, optionally subject-specific via classmb."""
        if self.n_classmb == 0:
            return torch.softmax(self.pi_logits, dim=0)   # [K]
        else:
            # Class-membership design matrix
            logits = W @ self.classmb_w.T                 # [N, K-1]
            # Internal implementation note
            ref = torch.zeros(N, 1, device=device)
            logits = torch.cat([logits, ref], dim=1)      # [N, K]
            return torch.softmax(logits, dim=1)            # [N, K]

    # Internal implementation note

    def _ll_rand_intercept(self,
                           resid: torch.Tensor,
                           subject_idx: torch.Tensor,
                           N: int, k: int) -> torch.Tensor:
        """Subject log-likelihood for a random-intercept Gaussian model."""
        sigma2 = self._sigma2(k)
        d2     = self._d2(k)

        # CUDA / GPU availability check
        n_i    = _scatter_sum(torch.ones_like(resid), subject_idx, N)
        sum_r  = _scatter_sum(resid,        subject_idx, N)
        sum_r2 = _scatter_sum(resid ** 2,   subject_idx, N)

        denom   = sigma2 + n_i * d2
        quad    = sum_r2 / sigma2 - d2 * sum_r ** 2 / (sigma2 * denom)
        log_det = (n_i - 1) * torch.log(sigma2) + torch.log(denom)

        return -0.5 * (n_i * LOG2PI + log_det + quad)     # [N]


    def _cor_matrix(self, t: torch.Tensor) -> torch.Tensor:
        if self.cor is None:
            raise RuntimeError("No residual correlation model is configured")
        cor_sigma2 = torch.exp(self.log_cor_sigma.clamp(-8, 8)) ** 2
        if self.cor == "BM":
            return cor_sigma2 * torch.minimum(t[:, None], t[None, :])
        rho = torch.nn.functional.softplus(self.log_ar_rho) + 1e-8
        return cor_sigma2 * torch.exp(-rho * torch.abs(t[:, None] - t[None, :]))

    def _random_effect_cov(self, k: int) -> torch.Tensor:
        if self.q == 1:
            return self._d2(k).reshape(1, 1)
        return self._D2x2(k)

    def _ll_subject_cor(self,
                        resid: torch.Tensor,
                        Z: torch.Tensor,
                        cor_time_obs: torch.Tensor,
                        subject_idx: torch.Tensor,
                        N: int, k: int) -> torch.Tensor:
        """Subject-level marginal likelihood with BM/AR residual correlation."""
        sigma2 = self._sigma2(k)
        D = self._random_effect_cov(k)
        out = []
        for i in range(N):
            mask = subject_idx == i
            r_i = resid[mask]
            z_i = Z[mask]
            t_i = cor_time_obs[mask]
            n_i = r_i.numel()
            eye = torch.eye(n_i, dtype=resid.dtype, device=resid.device)
            V = sigma2 * eye + z_i @ D @ z_i.T + self._cor_matrix(t_i)
            V = V + 1e-6 * eye
            try:
                L = torch.linalg.cholesky(V)
                sol = torch.cholesky_solve(r_i[:, None], L).squeeze(1)
                log_det = 2.0 * torch.log(torch.diagonal(L)).sum()
            except Exception:
                V_inv = torch.linalg.pinv(V)
                sol = V_inv @ r_i
                sign, log_det = torch.linalg.slogdet(V)
                log_det = torch.where(sign > 0, log_det, torch.logdet(V + 1e-4 * eye))
            quad = torch.dot(r_i, sol)
            out.append(-0.5 * (n_i * LOG2PI + log_det + quad))
        return torch.stack(out)

    def _ll_rand_slope(self,
                       resid: torch.Tensor,
                       time_obs: torch.Tensor,
                       subject_idx: torch.Tensor,
                       N: int, k: int) -> torch.Tensor:
        """Subject log-likelihood for random-intercept/random-slope Gaussian models."""
        sigma2 = self._sigma2(k)
        D      = self._D2x2(k)                             # [2, 2]
        eye2   = torch.eye(2, dtype=D.dtype, device=D.device)
        D_reg  = D + 1e-8 * eye2
        try:
            L_D = torch.linalg.cholesky(D_reg)
        except Exception:
            eigval, eigvec = torch.linalg.eigh(D_reg)
            eigval = eigval.clamp_min(1e-8)
            L_D = eigvec @ torch.diag(torch.sqrt(eigval))

        # Internal implementation note
        n_i    = _scatter_sum(torch.ones_like(resid),  subject_idx, N)  # [N]
        sum_r  = _scatter_sum(resid,                   subject_idx, N)  # [N]
        sum_rt = _scatter_sum(resid * time_obs,        subject_idx, N)  # [N]
        sum_r2 = _scatter_sum(resid ** 2,              subject_idx, N)  # [N]
        sum_t  = _scatter_sum(time_obs,                subject_idx, N)  # [N]
        sum_t2 = _scatter_sum(time_obs ** 2,           subject_idx, N)  # [N]

        # -- Z^TZ [N, 2, 2] ----------------------------------
        ZtZ = torch.stack([
            torch.stack([n_i,   sum_t],  dim=1),
            torch.stack([sum_t, sum_t2], dim=1),
        ], dim=1)                                          # [N, 2, 2]

        # -- Z^Tr [N, 2] -------------------------------------
        Ztr = torch.stack([sum_r, sum_rt], dim=1)         # [N, 2]

        # Internal implementation note
        # Use |sI + ZDZ'| = s^n |I + L'Z'ZL/s|, D = LL'.
        # This avoids the cancellation in log|D| + log|sD^-1 + Z'Z|
        # when the random-slope variance is close to zero.
        I2 = torch.eye(2, dtype=resid.dtype, device=resid.device).unsqueeze(0)
        L_batch = L_D.unsqueeze(0)
        B = I2 + (L_D.T.unsqueeze(0) @ ZtZ @ L_batch) / sigma2
        B = B + 1e-8 * I2
        try:
            L_B = torch.linalg.cholesky(B)
            log_det_B = 2.0 * torch.log(
                torch.diagonal(L_B, dim1=1, dim2=2)
            ).sum(dim=1)
        except Exception:
            sign_B, log_det_B = torch.linalg.slogdet(B)
            log_det_B = torch.where(sign_B > 0, log_det_B,
                                    torch.logdet(B + 1e-6 * I2))
        log_det = n_i * torch.log(sigma2) + log_det_B
        B_inv = _inv2x2(B)                                 # [N, 2, 2]

        # r'V^-1r = r'r/s - (L'Z'r)' B^-1 (L'Z'r) / s^2
        u = Ztr @ L_D                                      # [N, 2]
        u_col = u.unsqueeze(2)                             # [N, 2, 1]
        quad_inner = (u.unsqueeze(1) @ B_inv @
                      u_col).squeeze()                     # [N]
        quad = sum_r2 / sigma2 - quad_inner / (sigma2 ** 2)

        return -0.5 * (n_i * LOG2PI + log_det + quad)     # [N]

    # Log-likelihood calculation

    def compute_loglik(self,
                       X:           torch.Tensor,
                       Z:           torch.Tensor,
                       y:           torch.Tensor,
                       time_obs:    torch.Tensor,
                       subject_idx: torch.Tensor,
                       N:           int,
                       W:           Optional[torch.Tensor] = None,
                       cor_time_obs: Optional[torch.Tensor] = None
                       ) -> torch.Tensor:
        """Compute the marginal log-likelihood across all subjects."""
        dev = y.device
        pi = self._pi(N, W, dev)                          # Internal implementation note

        # Log-likelihood calculation
        ll_list = []
        for k in range(self.K):
            resid = y - X @ self._latent_beta()[k]        # [N_obs]
            if self.cor is not None:
                ct = time_obs if cor_time_obs is None else cor_time_obs
                ll_k = self._ll_subject_cor(
                    resid, Z, ct, subject_idx, N, k)
            elif self.q == 1:
                ll_k = self._ll_rand_intercept(
                    resid, subject_idx, N, k)
            else:
                ll_k = self._ll_rand_slope(
                    resid, time_obs, subject_idx, N, k)
            ll_list.append(ll_k)

        log_lik_mat = torch.stack(ll_list, dim=1)         # [N, K]

        # Internal implementation note
        if pi.dim() == 1:
            log_pi = torch.log(pi.clamp(1e-10)).unsqueeze(0)  # [1, K]
        else:
            log_pi = torch.log(pi.clamp(1e-10))               # [N, K]

        log_joint = log_lik_mat + log_pi                  # [N, K]
        log_marg  = torch.logsumexp(log_joint, dim=1)     # Internal implementation note
        return log_marg.sum()                              # Internal implementation note

    @torch.no_grad()
    def posterior_probs(self,
                        X, Z, y, time_obs,
                        subject_idx, N,
                        W=None,
                        cor_time_obs=None) -> torch.Tensor:
        """Return posterior class probabilities for each subject."""
        dev = y.device
        pi  = self._pi(N, W, dev)

        ll_list = []
        for k in range(self.K):
            resid = y - X @ self._latent_beta()[k]
            if self.cor is not None:
                ct = time_obs if cor_time_obs is None else cor_time_obs
                ll_k = self._ll_subject_cor(
                    resid, Z, ct, subject_idx, N, k)
            elif self.q == 1:
                ll_k = self._ll_rand_intercept(
                    resid, subject_idx, N, k)
            else:
                ll_k = self._ll_rand_slope(
                    resid, time_obs, subject_idx, N, k)
            ll_list.append(ll_k)

        log_lik_mat = torch.stack(ll_list, dim=1)         # [N, K]

        if pi.dim() == 1:
            log_pi = torch.log(pi.clamp(1e-10)).unsqueeze(0)
        else:
            log_pi = torch.log(pi.clamp(1e-10))

        log_joint = log_lik_mat + log_pi
        log_post  = log_joint - torch.logsumexp(
            log_joint, dim=1, keepdim=True)
        return torch.exp(log_post)                         # [N, K]

    def forward(self, X, Z, y, time_obs, subject_idx, N, W=None, cor_time_obs=None):
        """Return the negative log-likelihood for optimization."""
        return -self.compute_loglik(X, Z, y, time_obs,
                                    subject_idx, N, W, cor_time_obs)
