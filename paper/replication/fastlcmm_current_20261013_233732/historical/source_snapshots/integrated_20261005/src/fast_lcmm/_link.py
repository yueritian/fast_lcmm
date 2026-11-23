"""Link functions for FastLCMM latent process models."""

from __future__ import annotations
import torch
import torch.nn as nn
import numpy as np
from typing import Optional, Literal

try:
    from scipy.interpolate import BSpline
except Exception:  # pragma: no cover
    BSpline = None


def _r_default_range(y: np.ndarray) -> tuple[float, float]:
    """R lcmm default outcome range: round to 0.001 and expand outward."""
    arr = np.asarray(y, dtype=np.float64)
    y_min = float(np.nanmin(arr))
    y_max = float(np.nanmax(arr))
    min2 = round(y_min, 3)
    if y_min < min2:
        min2 -= 0.001
    max2 = round(y_max, 3)
    if y_max > max2:
        max2 += 0.001
    if max2 <= min2:
        max2 = min2 + 1.0
    return float(min2), float(max2)


# ══════════════════════════════════════════════════════════
# Internal implementation note
# ══════════════════════════════════════════════════════════

class LinkFunction(nn.Module):
    """Base class for monotone outcome link functions."""

    @property
    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward(self, y: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def inverse(self, u: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def log_jacobian(self, y: torch.Tensor) -> torch.Tensor:
        """Return log absolute derivative of the link at observed values."""
        # Internal implementation note
        y_ = y.detach().requires_grad_(True)
        with torch.enable_grad():
            gy = self.forward(y_)
            grad = torch.autograd.grad(
                gy.sum(), y_, create_graph=False)[0]
        return torch.log(grad.abs().clamp(1e-10))


# ══════════════════════════════════════════════════════════
# Internal implementation note
# ══════════════════════════════════════════════════════════

class LinearLink(LinkFunction):
    """Linear link.

    Single-marker and common-latent-process model fitters use a parameterized
    marker link, ``g(y) = (y - b1) / b2``. ``trainable=True`` enables that
    R-style parameterization without changing the public Python API.
    """

    def __init__(self, trainable: bool = False):
        super().__init__()
        self.trainable = bool(trainable)
        if self.trainable:
            self.intercept = nn.Parameter(torch.tensor(0.0))
            self.log_scale = nn.Parameter(torch.tensor(0.0))
        else:
            self.register_buffer("intercept", torch.tensor(0.0))
            self.register_buffer("log_scale", torch.tensor(0.0))

    def fit_range(self, y: np.ndarray):
        if not self.trainable:
            return
        arr = np.asarray(y, dtype=np.float64)
        y_min, y_max = _r_default_range(arr)
        loc = 0.5 * (y_min + y_max)
        scale = 0.5 * (y_max - y_min)
        if not np.isfinite(scale) or scale < 1e-6:
            scale = 1.0
        with torch.no_grad():
            self.intercept.copy_(torch.tensor(loc, dtype=self.intercept.dtype, device=self.intercept.device))
            self.log_scale.copy_(torch.tensor(np.log(scale), dtype=self.log_scale.dtype, device=self.log_scale.device))

    def _scale(self) -> torch.Tensor:
        if self.trainable:
            return torch.exp(self.log_scale.clamp(-8, 8)).clamp_min(1e-6)
        return torch.ones((), dtype=self.log_scale.dtype, device=self.log_scale.device)

    def forward(self, y):
        return (y - self.intercept) / self._scale()

    def inverse(self, u):
        return self.intercept + u * self._scale()

    def log_jacobian(self, y):
        if not self.trainable:
            return torch.zeros_like(y)
        return -torch.log(self._scale()).expand_as(y)


# ---------------------------------------------------------------------------
# V1.1 beta link
# ---------------------------------------------------------------------------


class BetaLink(LinkFunction):
    """R lcmm-style beta CDF link with four estimated link parameters."""

    eps = 1e-6

    def __init__(self, epsY: float = 0.5, n_quad: int = 128):
        super().__init__()
        self.epsY = float(epsY)
        self.n_quad = int(n_quad)
        self.beta1 = nn.Parameter(torch.tensor(0.0))
        self.beta2 = nn.Parameter(torch.tensor(0.0))
        self.beta3 = nn.Parameter(torch.tensor(0.0))
        self.log_beta4 = nn.Parameter(torch.tensor(0.0))
        self.register_buffer("y_min", torch.tensor(0.0))
        self.register_buffer("y_max", torch.tensor(1.0))
        self._range_fitted = False
        self._quad_cache = {}

    def fit_range(self, y: np.ndarray):
        arr = np.asarray(y, dtype=np.float64)
        y_min, y_max = _r_default_range(arr)
        self.y_min.copy_(torch.tensor(y_min, dtype=self.y_min.dtype, device=self.y_min.device))
        self.y_max.copy_(torch.tensor(y_max, dtype=self.y_max.dtype, device=self.y_max.device))
        self._range_fitted = True

    def _rescale(self, y: torch.Tensor) -> torch.Tensor:
        if not self._range_fitted:
            self.fit_range(y.detach().cpu().numpy())
        denom = (self.y_max - self.y_min + 2.0 * self.epsY).clamp(1e-8)
        z = (y - self.y_min + self.epsY) / denom
        return z.clamp(self.eps, 1.0 - self.eps)

    def _shape(self):
        # R lcmm beta link canonical parameters:
        # c1 = exp(b1) / [exp(b2) * (1 + exp(b1))]
        # c2 = 1       / [exp(b2) * (1 + exp(b1))]
        e1 = torch.exp(self.beta1.clamp(-30, 30))
        e2 = torch.exp(self.beta2.clamp(-30, 30))
        denom = (e2 * (1.0 + e1)).clamp(1e-12)
        alpha = e1 / denom
        beta = 1.0 / denom
        return alpha.clamp(1e-4, 1e4), beta.clamp(1e-4, 1e4)

    def _beta_pdf(self, z: torch.Tensor, alpha: torch.Tensor, beta: torch.Tensor) -> torch.Tensor:
        dtype = z.dtype
        z64 = z.to(torch.float64)
        alpha64 = alpha.to(torch.float64)
        beta64 = beta.to(torch.float64)
        log_norm = torch.lgamma(alpha64) + torch.lgamma(beta64) - torch.lgamma(alpha64 + beta64)
        pdf = torch.exp((alpha64 - 1.0) * torch.log(z64.clamp(self.eps))
                        + (beta64 - 1.0) * torch.log((1.0 - z64).clamp(self.eps))
                        - log_norm)
        return pdf.to(dtype)

    def _beta_cdf(self, z: torch.Tensor, alpha: torch.Tensor, beta: torch.Tensor) -> torch.Tensor:
        # R lcmm uses the regularized incomplete beta CDF. PyTorch does not
        # expose betainc with autograd, so integrate after the substitution
        # t = z * u^(1/alpha). This analytically cancels the zero-endpoint
        # singularity that appears when alpha < 1. A fixed Gauss-Legendre rule
        # gives R-level accuracy without sacrificing autograd through the beta
        # parameters.
        dtype = z.dtype
        alpha_c = alpha.to(torch.float64).clamp(1e-4, 1e4)
        beta_c = beta.to(torch.float64).clamp(1e-4, 1e4)
        z_c = z.to(torch.float64).clamp(self.eps, 1.0 - self.eps)
        key = (self.n_quad, z.device.type, z.device.index)
        cached = self._quad_cache.get(key)
        if cached is None:
            nodes, weights = np.polynomial.legendre.leggauss(self.n_quad)
            u_np = 0.5 * (nodes + 1.0)
            w_np = 0.5 * weights
            u = torch.as_tensor(u_np, dtype=torch.float64, device=z.device)
            w = torch.as_tensor(w_np, dtype=torch.float64, device=z.device)
            self._quad_cache[key] = (u, w)
        else:
            u, w = cached
        u_pow = u.pow(1.0 / alpha_c)
        log_norm = torch.lgamma(alpha_c) + torch.lgamma(beta_c) - torch.lgamma(alpha_c + beta_c)
        log_prefactor = alpha_c * torch.log(z_c).unsqueeze(1) - torch.log(alpha_c) - log_norm
        log_kernel = (beta_c - 1.0) * torch.log1p(-(z_c.unsqueeze(1) * u_pow).clamp_max(1.0 - self.eps))
        integral = torch.exp(log_prefactor + log_kernel)
        cdf = (integral * w).sum(dim=1)
        return cdf.clamp(self.eps, 1.0 - self.eps).to(dtype)

    def forward(self, y):
        z = self._rescale(y)
        alpha, beta = self._shape()
        h = self._beta_cdf(z, alpha, beta)
        beta3 = self.beta3
        beta4 = torch.exp(self.log_beta4.clamp(-20, 20)).clamp_min(1e-4)
        return (h - beta3) / beta4

    def inverse(self, u):
        lo = self.y_min.expand_as(u)
        hi = self.y_max.expand_as(u)
        for _ in range(40):
            mid = (lo + hi) / 2
            val = self.forward(mid)
            lo = torch.where(val < u, mid, lo)
            hi = torch.where(val >= u, mid, hi)
        return (lo + hi) / 2

    def log_jacobian(self, y):
        z = self._rescale(y)
        alpha, beta = self._shape()
        beta4 = torch.exp(self.log_beta4.clamp(-20, 20)).clamp_min(1e-4)
        denom = (self.y_max - self.y_min + 2.0 * self.epsY).clamp(1e-8)
        pdf = self._beta_pdf(z, alpha, beta)
        return torch.log(pdf.clamp(1e-12)) - torch.log(beta4) - torch.log(denom)


class SplinesLink(LinkFunction):
    """Quadratic I-spline link following R lcmm's parameter count."""

    def __init__(self, intnodes: int = 5, node_type: str = "quant"):
        super().__init__()
        self.n_nodes = int(intnodes)
        self.node_type = node_type
        init = torch.ones(self.n_nodes + 2)
        init[0] = 0.0
        self.raw_coef = nn.Parameter(init)
        self.register_buffer("knots", torch.zeros(self.n_nodes))
        self._knots_fitted = False
        self._basis_cache_key = None
        self._basis_cache = None

    def fit_knots(self, y: np.ndarray):
        arr = np.asarray(y, dtype=np.float64)
        y_min, y_max = _r_default_range(arr)
        if self.node_type == "equi":
            knots_np = np.linspace(y_min, y_max, self.n_nodes)
        else:
            probs = np.linspace(0, 100, self.n_nodes)
            knots_np = np.percentile(arr, probs)
            knots_np[0] = y_min
            knots_np[-1] = y_max
        # Avoid duplicate boundary knots on discrete or rounded outcomes.
        knots_np = np.maximum.accumulate(knots_np + np.arange(len(knots_np)) * 1e-8)
        self.knots.copy_(torch.tensor(knots_np, dtype=self.knots.dtype, device=self.knots.device))
        self._knots_fitted = True
        self._basis_cache_key = None
        self._basis_cache = None

    def _basis_numpy(self, y_np: np.ndarray):
        if BSpline is None:
            raise ImportError("scipy is required for the R-style I-spline link")
        knots = self.knots.detach().cpu().numpy().astype(float)
        degree = 2
        internal = knots[1:-1]
        t = np.r_[np.repeat(knots[0], degree + 1), internal, np.repeat(knots[-1], degree + 1)]
        n_basis = len(t) - degree - 1
        y_clip = np.clip(y_np.astype(float), knots[0], knots[-1])
        m_vals = []
        i_vals = []
        for j in range(n_basis):
            c = np.zeros(n_basis)
            c[j] = 1.0
            spl = BSpline(t, c, degree, extrapolate=False)
            anti = spl.antiderivative()
            area = float(anti(knots[-1]) - anti(knots[0]))
            if area <= 0:
                m_y = np.nan_to_num(spl(y_clip), nan=0.0)
                i_y = np.zeros_like(y_clip, dtype=float)
            else:
                m_y = np.nan_to_num(spl(y_clip), nan=0.0) / area
                i_y = (np.nan_to_num(anti(y_clip), nan=0.0) - float(anti(knots[0]))) / area
                i_y = np.clip(i_y, 0.0, 1.0)
            m_vals.append(m_y)
            i_vals.append(i_y)
        return np.column_stack(i_vals), np.column_stack(m_vals)

    def _coef(self):
        intercept = self.raw_coef[0]
        positive = self.raw_coef[1:] ** 2
        return intercept, positive

    def _basis_tensors(self, y: torch.Tensor):
        if not self._knots_fitted:
            self.fit_knots(y.detach().cpu().numpy())
        knots_key = tuple(float(v) for v in self.knots.detach().cpu().numpy())
        cache_key = (
            int(y.data_ptr()),
            0 if torch.is_inference(y) else int(y._version),
            tuple(y.shape),
            tuple(y.stride()),
            str(y.dtype),
            str(y.device),
            knots_key,
        )
        if torch.is_inference(y) or self._basis_cache_key != cache_key or self._basis_cache is None:
            ibasis_np, mbasis_np = self._basis_numpy(y.detach().cpu().numpy())
            self._basis_cache = (
                torch.tensor(ibasis_np, dtype=y.dtype, device=y.device),
                torch.tensor(mbasis_np, dtype=y.dtype, device=y.device),
            )
            self._basis_cache_key = cache_key
            # Hold the input alive so a new tensor cannot reuse its address.
            self._basis_cache_input = y
        return self._basis_cache

    def forward(self, y: torch.Tensor) -> torch.Tensor:
        ibasis, _ = self._basis_tensors(y)
        intercept, positive = self._coef()
        return intercept + ibasis @ positive[:ibasis.shape[1]]

    def inverse(self, u: torch.Tensor) -> torch.Tensor:
        lo = self.knots[0].expand_as(u)
        hi = self.knots[-1].expand_as(u)
        for _ in range(40):
            mid = (lo + hi) / 2
            val = self.forward(mid)
            lo = torch.where(val < u, mid, lo)
            hi = torch.where(val >= u, mid, hi)
        return (lo + hi) / 2

    def log_jacobian(self, y: torch.Tensor) -> torch.Tensor:
        _, mbasis = self._basis_tensors(y)
        _, positive = self._coef()
        deriv = mbasis @ positive[:mbasis.shape[1]]
        return torch.log(deriv.clamp(1e-12))


# ══════════════════════════════════════════════════════════
# Ordinal threshold-link path
# ══════════════════════════════════════════════════════════

class ThresholdsLink(LinkFunction):
    """R lcmm-style ordinal threshold link for categorical outcomes.

    For an ordinal marker with categories 0..C-1, R lcmm uses a latent
    Gaussian process L and thresholds b: Y=c iff b_c < L <= b_(c+1),
    with b_0=-inf and b_C=+inf. The first finite threshold is free;
    later thresholds are constrained to increase by squared increments.
    """

    def __init__(self, n_categories: int):
        super().__init__()
        if n_categories < 2:
            raise ValueError("thresholds link requires at least two categories")
        self.C = int(n_categories)
        self.first_threshold = nn.Parameter(torch.tensor(-1.5))
        if self.C > 2:
            init_delta = torch.full((self.C - 2,), 1.5 ** 0.5)
        else:
            init_delta = torch.empty(0)
        self.raw_delta = nn.Parameter(init_delta)

    @property
    def thresholds(self) -> torch.Tensor:
        """Finite thresholds b_1..b_(C-1), constrained to be increasing."""
        if self.raw_delta.numel() == 0:
            return self.first_threshold.reshape(1)
        increments = self.raw_delta.pow(2).clamp_min(1e-8)
        return torch.cat([
            self.first_threshold.reshape(1),
            self.first_threshold + increments.cumsum(0)
        ])

    def forward(self, y: torch.Tensor) -> torch.Tensor:
        """Map categories to threshold interval midpoints for initialization only."""
        tau = self.thresholds
        c = y.long().clamp(0, self.C - 1)
        if self.C == 2:
            mids = torch.stack([tau[0] - 0.5, tau[0] + 0.5])
            return mids[c]

        gaps = (tau[1:] - tau[:-1]).clamp_min(1e-4)
        first = tau[0] - 0.5 * gaps[0]
        middle = 0.5 * (tau[:-1] + tau[1:])
        last = tau[-1] + 0.5 * gaps[-1]
        mids = torch.cat([first.reshape(1), middle, last.reshape(1)])
        return mids[c]

    def inverse(self, u: torch.Tensor) -> torch.Tensor:
        """Continuous latent process value -> most likely ordinal category."""
        tau = self.thresholds
        return (u.unsqueeze(1) > tau.unsqueeze(0)).sum(dim=1).float()

    def log_prob_ordinal(self,
                         y: torch.Tensor,
                         eta: torch.Tensor,
                         sigma: torch.Tensor | float = 1.0) -> torch.Tensor:
        """Log P(Y=c | eta) under the latent Gaussian threshold model."""
        tau = self.thresholds
        c = y.long().clamp(0, self.C - 1)
        tau_full = torch.cat([
            torch.tensor([-1e6], dtype=tau.dtype, device=tau.device),
            tau,
            torch.tensor([1e6], dtype=tau.dtype, device=tau.device)
        ])
        sigma_t = torch.as_tensor(sigma, dtype=eta.dtype, device=eta.device).clamp_min(1e-6)
        inv_sqrt2 = torch.tensor(0.7071067811865475, dtype=eta.dtype, device=eta.device)
        lo = 0.5 * (1.0 + torch.erf(((tau_full[c] - eta) / sigma_t) * inv_sqrt2))
        hi = 0.5 * (1.0 + torch.erf(((tau_full[c + 1] - eta) / sigma_t) * inv_sqrt2))
        return torch.log((hi - lo).clamp(1e-10))

    def log_jacobian(self, y: torch.Tensor) -> torch.Tensor:
        return torch.zeros_like(y)


# ══════════════════════════════════════════════════════════
# Internal implementation note
# ══════════════════════════════════════════════════════════

def make_link(link: str,
              intnodes: int = 5,
              epsY: float = 0.5,
              node_type: str = "quant",
              n_categories: int = 4,
              trainable: bool = False) -> LinkFunction:
    """Create a link-function object from a public link name."""
    link = link.lower()
    if link == "linear":
        return LinearLink(trainable=trainable)
    elif link == "beta":
        return BetaLink(epsY=epsY)
    elif link == "splines":
        return SplinesLink(intnodes=intnodes, node_type=node_type)
    elif link == "thresholds":
        return ThresholdsLink(n_categories=n_categories)
    else:
        raise ValueError(
            f"Unknown link={link!r}. Supported links are: linear, beta, splines, thresholds.")
