"""GPU-accelerated latent class mixed models for longitudinal data.

The public API exposes single-outcome ``hlme``/``lcmm`` and supported
common-latent-process ``multlcmm`` workflows.
"""

from ._fit import hlme, hlme_spline
from ._lcmm import lcmm
from ._multlcmm import (
    multlcmm,
    FastMultLCMMResult,
)
from ._result import FastLCMMResult
from ._postfit import (
    summarytable,
    postprob,
    plot_trajectories,
    plot_rep_logliks,
    adjusted_rand_index,
    hessian_se,
    ci_beta,
    wald_test,
    predict_y,
    epoce,
    WaldMult,
    externVar,
    VarExpl,
    Diffepoce,
)
from ._data import load_data_hlme, load_paquid, simulate_lcmm
from ._check import are_you_ok

__version__ = "1.1.1.dev0"

__all__ = [
    "FitWarning",
    "FitError",
    "hlme",
    "hlme_spline",
    "lcmm",
    "multlcmm",
    "FastMultLCMMResult",
    "FastLCMMResult",
    "summarytable",
    "postprob",
    "plot_trajectories",
    "plot_rep_logliks",
    "adjusted_rand_index",
    "hessian_se",
    "ci_beta",
    "wald_test",
    "predict_y",
    "epoce",
    "WaldMult",
    "externVar",
    "VarExpl",
    "Diffepoce",
    "load_data_hlme",
    "load_paquid",
    "simulate_lcmm",
    "are_you_ok",
]


from ._selection import FitWarning, FitError
