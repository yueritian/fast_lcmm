"""Spline basis helpers for time effects."""

from __future__ import annotations
import re
import numpy as np
from typing import Optional, Literal


class SplineBasis:
    """Natural cubic or B-spline basis transformer for time effects."""

    def __init__(self,
                 method: Literal["ns", "bs"],
                 df:     int,
                 degree: int = 3):
        self.method = method
        self.df     = df
        self.degree = degree
        self.knots          = None   # Internal implementation note
        self.boundary_knots = None
        self._fitted        = False
        self._basis_scale   = None

    def fit(self, t: np.ndarray) -> "SplineBasis":
        """Fit boundary and internal knots from observed time values."""
        t = np.asarray(t, dtype=np.float64).ravel()
        self.boundary_knots = np.array([t.min(), t.max()])

        if self.method == "ns":
            # Spline basis handling
            # -> n_interior_knots = df - 1
            n_inner = max(self.df - 1, 0)
        else:
            # Internal implementation note
            # -> n_inner = df - degree - 1
            n_inner = max(self.df - self.degree - 1, 0)

        if n_inner > 0:
            pcts = np.linspace(0, 100, n_inner + 2)[1:-1]
            self.knots = np.percentile(t, pcts)
        else:
            self.knots = np.array([])

        self._fitted = True
        self._basis_scale = None
        if self.method == "ns":
            self._ns_basis(t)
        return self

    def transform(self, t: np.ndarray) -> np.ndarray:
        """Transform time values into the fitted spline basis."""
        if not self._fitted:
            raise RuntimeError("SplineBasis must be fitted before calling transform().")

        t = np.asarray(t, dtype=np.float64).ravel()

        if self.method == "ns":
            return self._ns_basis(t)
        else:
            return self._bs_basis(t)

    # Spline basis handling

    def _ns_basis(self, t: np.ndarray) -> np.ndarray:
        """Build a natural cubic spline basis."""
        kn = self.knots
        bk = self.boundary_knots
        K  = len(kn) + 2   # Internal implementation note

        all_k = np.concatenate([[bk[0]], kn, [bk[1]]])

        def _d(j: int) -> np.ndarray:
            """Return the truncated cubic component for one knot."""
            xi_j = all_k[j]
            xi_K = all_k[-1]      # Internal implementation note
            xi_K1 = all_k[-2]     # Internal implementation note

            pos_j  = np.maximum(t - xi_j,  0) ** 3
            pos_K1 = np.maximum(t - xi_K1, 0) ** 3
            pos_K  = np.maximum(t - xi_K,  0) ** 3

            lam = (xi_K - xi_j) / (xi_K - xi_K1)
            return pos_j - lam * pos_K1 + (lam - 1) * pos_K

        # Internal implementation note
        cols = [np.ones(len(t)), t]
        for j in range(K - 2):
            cols.append(_d(j))

        X = np.column_stack(cols)

        # Internal implementation note
        if self._basis_scale is None:
            self._basis_scale = np.abs(X).max(axis=0)
            self._basis_scale[self._basis_scale < 1e-10] = 1.0
        return X / self._basis_scale

    # Spline basis handling

    def _bs_basis(self, t: np.ndarray) -> np.ndarray:
        """Build a B-spline basis using SciPy."""
        from scipy.interpolate import BSpline

        deg = self.degree
        bk  = self.boundary_knots
        kn  = self.knots

        # Internal implementation note
        all_knots = np.concatenate([
            np.repeat(bk[0], deg + 1),
            kn,
            np.repeat(bk[1], deg + 1),
        ])

        n_basis = len(all_knots) - deg - 1

        # Internal implementation note
        t_clipped = np.clip(t, bk[0], bk[1])

        cols = []
        for i in range(n_basis):
            c = np.zeros(n_basis)
            c[i] = 1.0
            cols.append(BSpline(all_knots, c, deg)(t_clipped))

        return np.column_stack(cols)   # [N, n_basis]


# ==========================================================
# Internal implementation note
# ==========================================================

def parse_spline_spec(rhs: str) -> Optional[dict]:
    """Parse ns(...) or bs(...) terms from the right-hand side formula."""
    # Internal implementation note
    m = re.search(
        r'(ns|bs)\s*\(\s*(\w+)\s*,\s*df\s*=\s*(\d+)'
        r'(?:\s*,\s*degree\s*=\s*(\d+))?\s*\)',
        rhs, re.IGNORECASE)

    if not m:
        return None

    method   = m.group(1).lower()
    time_col = m.group(2)
    df       = int(m.group(3))
    degree   = int(m.group(4)) if m.group(4) else 3

    return {
        "method":   method,
        "df":       df,
        "degree":   degree,
        "time_col": time_col,
    }
