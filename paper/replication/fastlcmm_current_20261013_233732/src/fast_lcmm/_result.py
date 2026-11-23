"""Result containers for fitted FastLCMM models."""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Optional, List
import numpy as np
import pandas as pd
from ._selection import FitDiagnosticsMixin


@dataclass
class FastLCMMResult(FitDiagnosticsMixin):
    """Container for fitted FastLCMM model results and post-fit summaries."""

    # Internal implementation note
    ng:      int
    loglik:  float
    BIC:     float
    AIC:     float
    npm:     int
    conv:    int      # Internal implementation note
    niter:   int

    # Internal implementation note
    fixef:       np.ndarray = field(default_factory=lambda: np.array([]))
    fixef_se:    Optional[np.ndarray] = None
    stderr:      np.ndarray = field(default_factory=lambda: np.array([]))
    ranef_var:   np.ndarray = field(default_factory=lambda: np.array([]))
    proportions: np.ndarray = field(default_factory=lambda: np.array([]))

    # Internal implementation note
    pprob:          Optional[pd.DataFrame] = None
    assigned_class: np.ndarray = field(default_factory=lambda: np.array([]))
    subject_ids:    np.ndarray = field(default_factory=lambda: np.array([]))
    avg_postprob:   float = 0.0

    # Internal implementation note
    rep_logliks:   List[float] = field(default_factory=list)
    n_subjects:    int = 0
    n_obs:         int = 0
    fixed_formula:   str = ""
    mixture_formula: str = ""
    random_formula:  str = ""
    classmb_formula: str = ""

    # Internal implementation note
    _y_mean:      float = 0.0
    _y_std:       float = 1.0
    _time_scale:  float = 1.0
    _degree:      int   = 1
    _n_fixed:     int   = 2
    _model_kind: str = ""
    _model_config: dict = field(default_factory=dict)
    _model_state: dict = field(default_factory=dict)
    _loglik_scale: str = ""
    _loglik_scaled: float = np.nan
    _covariance_time_scale_corrected: bool = False
    rep_diagnostics: list[dict] = field(default_factory=list)
    fixef_cov: Optional[np.ndarray] = None
    bootstrap_diagnostics: dict = field(default_factory=dict)
    fit_diagnostics: dict = field(default_factory=dict)

    # ─────────────────────────────────────────────────────
    # Internal implementation note
    # ─────────────────────────────────────────────────────

    def summary(self):
        W = 56
        print("=" * W)
        print("  Latent Class Mixed Model  (fastlcmm)")
        print("=" * W)
        print(f"  Fixed formula   : {self.fixed_formula}")
        if self.mixture_formula:
            print(f"  Mixture formula : {self.mixture_formula}")
        print(f"  Random formula  : {self.random_formula}")
        if self.classmb_formula:
            print(f"  ClassMB formula : {self.classmb_formula}")
        print(f"  Subjects (N)    : {self.n_subjects}")
        print(f"  Observations    : {self.n_obs}")
        print()
        print(f"  Classes (ng)    : {self.ng}")
        print(f"  Parameters(npm) : {self.npm}")
        print(f"  log-likelihood  : {self.loglik:.4f}")
        print(f"  AIC             : {self.AIC:.4f}")
        print(f"  BIC             : {self.BIC:.4f}")
        conv_str = ("Converged (1)"
                    if self.conv == 1 else
                    f"Not converged ({self.niter} iterations)")
        print(f"  Convergence     : {conv_str}")
        print(f"  Fit status      : {self.fit_status}")
        if self.fit_warnings:
            print(f"  Fit warnings    : {', '.join(self.fit_warnings)}")
        print()

        print("  Class proportions:")
        for k in range(self.ng):
            n_k = int((self.assigned_class == k).sum())
            pct = 100 * self.proportions[k]
            print(f"    Class {k+1}: pi={self.proportions[k]:.4f}"
                  f"  n={n_k}  ({pct:.1f}%)")
        print()

        # Internal implementation note
        n_p = self.fixef.shape[1] if self.fixef.ndim == 2 else 1
        col_names = ["intercept"] + [
            f"time^{d}" if d > 1 else "time"
            for d in range(1, n_p)
        ]
        hdr = f"  {'':8s}" + "".join(f"{c:>12s}" for c in col_names)
        if self.fixef_se is not None:
            hdr += "".join(f"{'SE('+c+')':>12s}" for c in col_names)
        print("  Fixed effects beta (original scale):")
        print(hdr)
        for k in range(self.ng):
            row = f"  Class {k+1:2d}" + "".join(
                f"{b:>12.4f}" for b in self.fixef[k])
            if self.fixef_se is not None:
                row += "".join(
                    f"{s:>12.4f}" for s in self.fixef_se[k])
            print(row)
        print()

        print("  Residual std dev per class:")
        for k in range(self.ng):
            print(f"    Class {k+1}: sigma={self.stderr[k]:.4f}")
        print()

        quality = "Good" if self.avg_postprob > 0.7 else "Moderate"
        print(f"  Avg max posterior prob: "
              f"{self.avg_postprob:.4f}  [{quality}]")
        print("=" * W)

    def __repr__(self) -> str:
        return (f"FastLCMMResult(ng={self.ng}, "
                f"loglik={self.loglik:.2f}, "
                f"BIC={self.BIC:.2f}, "
                f"conv={'OK' if self.conv==1 else 'NO'})")
