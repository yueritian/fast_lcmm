"""Link functions for FastLCMM latent process models."""

from __future__ import annotations
import math
import torch
import torch.nn as nn
import numpy as np
from typing import Optional, Literal

# A fixed integration rule for smooth log-gamma differences, not data weights.
_beta_gamma_nodes, _beta_gamma_weights = np.polynomial.legendre.leggauss(16)
_beta_gamma_nodes = (_beta_gamma_nodes+1)/2
_beta_gamma_weights = _beta_gamma_weights/2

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

    def numerical_guard_reasons(self):
        return ['linear_scale_guard'] if self.trainable and bool(self.log_scale.detach().abs() >= 8) else []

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
        if not math.isfinite(self.epsY) or self.epsY < 0:
            raise ValueError('epsY must be finite and nonnegative')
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
        denom = self.y_max - self.y_min + 2.0 * self.epsY
        if not bool(torch.isfinite(denom) and denom > 0):
            raise FloatingPointError('Beta rescaling requires a finite positive range')
        z = (y - self.y_min + self.epsY) / denom
        if not bool(torch.isfinite(z).all() and (z > 0).all() and (z < 1).all()):
            raise FloatingPointError('Beta observations must rescale strictly inside (0, 1); check range and epsY')
        return z

    def _shape(self):
        # R lcmm beta link canonical parameters:
        # c1 = exp(b1) / [exp(b2) * (1 + exp(b1))]
        # c2 = 1       / [exp(b2) * (1 + exp(b1))]
        # log-sigmoid avoids overflowing exp(beta1) without changing shapes.
        alpha = torch.exp(torch.nn.functional.logsigmoid(self.beta1) - self.beta2)
        beta = torch.exp(torch.nn.functional.logsigmoid(-self.beta1) - self.beta2)
        return alpha, beta

    def _scale(self):
        """Effective positive scale used by the likelihood and exported results."""
        return torch.exp(self.log_beta4)

    def numerical_guard_reasons(self):
        reasons = []
        with torch.no_grad():
            scale = self._scale()
            if not bool(torch.isfinite(scale) and scale > 0):
                reasons.append("beta_scale_not_representable")
            a, b = self._shape()
            if not bool(torch.isfinite(a) and torch.isfinite(b) and a > 0 and b > 0):
                reasons.append("beta_shape_not_representable")
        return reasons

    def _beta_log_pdf(self, z: torch.Tensor, alpha: torch.Tensor, beta: torch.Tensor) -> torch.Tensor:
        dtype = z.dtype
        z64 = z.to(torch.float64)
        alpha64 = alpha.to(torch.float64)
        beta64 = beta.to(torch.float64)
        log_norm = torch.lgamma(alpha64) + torch.lgamma(beta64) - torch.lgamma(alpha64 + beta64)
        log_pdf = ((alpha64 - 1.0) * torch.log(z64)
                   + (beta64 - 1.0) * torch.log1p(-z64) - log_norm)
        return log_pdf.to(dtype)

    def _beta_pdf(self, z: torch.Tensor, alpha: torch.Tensor, beta: torch.Tensor) -> torch.Tensor:
        return self._beta_log_pdf(z, alpha, beta).exp()

    def _beta_lower_cdf(self, z: torch.Tensor, alpha: torch.Tensor, beta: torch.Tensor,
                        log_normalization: Optional[torch.Tensor] = None) -> torch.Tensor:
        # DLMF 8.17(v): regularized incomplete beta via a continued fraction.
        # Modified Lentz evaluation avoids narrow layers that defeat fixed
        # quadrature for very small or very large shapes. The caller chooses
        # the convergent tail; autograd differentiates the same finite fraction.
        # https://dlmf.nist.gov/8.17#v
        dtype = z.dtype
        alpha_c = alpha.to(torch.float64)
        beta_c = beta.to(torch.float64)
        z_c = z.to(torch.float64)
        if not bool(torch.isfinite(alpha_c).all() and torch.isfinite(beta_c).all()
                    and (alpha_c > 0).all() and (beta_c > 0).all()
                    and torch.isfinite(z_c).all() and (z_c > 0).all() and (z_c < 1).all()):
            raise FloatingPointError('Incomplete beta requires finite positive shapes and an interior argument')
        alpha_c, beta_c, z_c = torch.broadcast_tensors(alpha_c, beta_c, z_c)

        def protect(value):
            return torch.where(value.abs() < 1e-100,
                               torch.where(value < 0, -1e-100, 1e-100), value)

        c = torch.ones_like(z_c)
        d = 1 / protect(1 - (alpha_c + beta_c) * z_c / (alpha_c + 1))
        fraction = d
        for iteration in range(1, 501):
            twice = 2 * iteration
            coefficient = iteration * (beta_c-iteration) * z_c / (
                (alpha_c-1+twice) * (alpha_c+twice))
            d = 1 / protect(1 + coefficient*d)
            c = protect(1 + coefficient/c)
            fraction = fraction*d*c
            coefficient = -(alpha_c+iteration) * (alpha_c+beta_c+iteration) * z_c / (
                (alpha_c+twice) * (alpha_c+1+twice))
            d = 1 / protect(1 + coefficient*d)
            c = protect(1 + coefficient/c)
            delta = d*c
            fraction = fraction*delta
            if iteration >= 8 and bool(((delta.detach()-1).abs() < 2e-14).all()):
                break
        else:
            raise FloatingPointError("Incomplete beta continued fraction did not converge in 500 iterations")
        log_norm = (torch.lgamma(alpha_c) + torch.lgamma(beta_c) - torch.lgamma(alpha_c+beta_c)
                    if log_normalization is None else log_normalization)
        prefactor = torch.exp(alpha_c*torch.log(z_c) + beta_c*torch.log1p(-z_c) - log_norm)
        cdf = prefactor*fraction/alpha_c
        if not bool(torch.isfinite(cdf).all() and (cdf >= -1e-12).all() and (cdf <= 1+1e-12).all()):
            raise FloatingPointError('Incomplete beta continued fraction produced an invalid probability')
        return cdf.clamp(0.0, 1.0).to(dtype)

    def _small_shape_complement(self, z, alpha, beta):
        """Evaluate 1-I_z(a,b) without subtracting an almost-unit CDF.

        DLMF 8.17.7 gives I_z = z**a/(a*B(a,b)) * (1+a*series).
        Its log-gamma term is a*integral(psi(b+a*t)-psi(1+a*t), t=0..1).
        On a<=0.1, a/b<=1, z<=0.5, b*z<=1 this integral is smooth
        and the power series converges rapidly. Both remain differentiable.
        https://dlmf.nist.gov/8.17#ii
        """
        dtype = z.dtype
        z, a, b = [value.to(torch.float64) for value in (z, alpha, beta)]
        nodes = torch.as_tensor(_beta_gamma_nodes, dtype=z.dtype, device=z.device)
        weights = torch.as_tensor(_beta_gamma_weights, dtype=z.dtype, device=z.device)
        small_b = b < 1
        gamma_term = torch.zeros_like(a)
        if bool(small_b.any()):
            aa, bb = a[small_b, None], b[small_b, None]
            offset = aa*nodes
            # psi(x)=psi(1+x)-1/x: scale before division to avoid
            # digamma overflow for finite positive subnormal shapes.
            scaled_difference = (aa*(torch.digamma(1+bb+offset)-torch.digamma(1+offset))
                                 -aa/(bb+offset))
            gamma_term = gamma_term.masked_scatter(small_b, (scaled_difference*weights).sum(-1))
        if bool((~small_b).any()):
            aa, bb = a[~small_b, None], b[~small_b, None]
            difference = torch.digamma(bb+aa*nodes)-torch.digamma(1+aa*nodes)
            gamma_term = gamma_term.masked_scatter(~small_b, aa[:, 0]*(difference*weights).sum(-1))
        if not bool(torch.isfinite(gamma_term).all()):
            raise FloatingPointError('Small-shape beta log-gamma difference is not finite')
        coefficient, series = torch.ones_like(z), torch.zeros_like(z)
        for n in range(1, 129):
            coefficient = coefficient*(n-b)*z/n
            term = coefficient/(a+n)
            series = series+term
            # The geometric envelope also prevents premature termination of
            # shape derivatives when an integer b makes the value series end.
            if n >= 8 and bool(((term.detach().abs() <= 2e-15*(1+series.detach().abs()))
                               & (z.detach().pow(n) <= 2e-15)).all()):
                break
        else:
            raise FloatingPointError('Small-shape beta series did not converge in 128 terms')
        log_cdf = a*torch.log(z)+gamma_term+torch.log1p(a*series)
        if not bool(torch.isfinite(log_cdf).all()):
            raise FloatingPointError('Small-shape beta log probability is not finite')
        complement = -torch.expm1(log_cdf)
        if not bool(torch.isfinite(complement).all() and (complement >= 0).all() and (complement <= 1).all()):
            raise FloatingPointError('Small-shape beta series produced an invalid probability')
        return complement.to(dtype)

    def _beta_tail(self, z, alpha, beta):
        # Keep the observation computations vectorized. Only shape-only
        # normalization and small-shape quadrature share scalar expressions.
        lower = z <= (alpha + 1) / (alpha + beta + 2)
        argument = torch.where(lower, z, 1.0-z)
        first = torch.where(lower, alpha, beta)
        second = torch.where(lower, beta, alpha)
        shared_shapes = alpha.numel() == 1 and beta.numel() == 1
        log_normalization = None
        if shared_shapes:
            a0, b0 = alpha.reshape(()).double(), beta.reshape(()).double()
            log_normalization = torch.lgamma(a0)+torch.lgamma(b0)-torch.lgamma(a0+b0)
        tail = self._beta_lower_cdf(argument, first, second, log_normalization)
        # A well-converging continued fraction can still return a probability
        # almost equal to one. Keep the actual smaller tail for link centering.
        switch = tail.detach() > .5
        if bool(switch.any()):
            first, second, argument = torch.broadcast_tensors(first, second, argument)
            q, a, b = argument[switch], first[switch], second[switch]
            series_region = (a <= .1) & (a <= b) & (q <= .5) & (b*q <= 1.)
            replacement = torch.zeros_like(q)
            if bool(series_region.any()):
                if shared_shapes:
                    # Split only this small-shape correction, not the main
                    # continued fraction: duplicating that loop adds GPU
                    # launch overhead. Both sides retain their own derivatives,
                    # even when the shape values happen to be equal.
                    orientation = lower[switch]
                    for side in (True, False):
                        mask = series_region & (orientation if side else ~orientation)
                        if bool(mask.any()):
                            aa, bb = (a0, b0) if side else (b0, a0)
                            replacement = replacement.masked_scatter(mask,
                                self._small_shape_complement(q[mask], aa, bb))
                else:
                    replacement = replacement.masked_scatter(series_region,
                        self._small_shape_complement(q[series_region], a[series_region], b[series_region]))
            other = ~series_region
            if bool(other.any()):
                replacement = replacement.masked_scatter(other,
                    self._beta_lower_cdf(1-q[other], b[other], a[other], log_normalization))
            tail = tail.masked_scatter(switch, replacement)
            lower = torch.logical_xor(lower, switch)
        return lower, tail

    def _beta_cdf(self, z: torch.Tensor, alpha: torch.Tensor, beta: torch.Tensor) -> torch.Tensor:
        lower, tail = self._beta_tail(z, alpha, beta)
        return torch.where(lower, tail, 1.0 - tail)

    def forward(self, y):
        z = self._rescale(y)
        alpha, beta = self._shape()
        lower, tail = self._beta_tail(z, alpha, beta)
        beta3 = self.beta3
        beta4 = self._scale()
        if not bool(torch.isfinite(beta4) and beta4 > 0):
            raise FloatingPointError('Beta scale is not representable as a finite positive number')
        centered = torch.where(lower, tail - beta3, (1.0 - beta3) - tail)
        return centered / beta4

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
        beta4 = self._scale()
        denom = self.y_max - self.y_min + 2.0 * self.epsY
        return self._beta_log_pdf(z, alpha, beta) - torch.log(beta4) - torch.log(denom)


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
