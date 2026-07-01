"""GPU-accelerated single-outcome latent class mixed models.

The stable scope exposes single-outcome ``hlme``/``lcmm`` and continuous common-latent-process ``multlcmm`` workflows.
Joint models are future modules and are intentionally not exported in this refactor stage.
"""

from ._fit import hlme, hlme_spline
from ._lcmm import lcmm
from ._multlcmm import (
    multlcmm,
    multlcmm_likelihood_diagnostic,
    multlcmm_result_from_fast_parameters,
    multlcmm_result_from_r_parameters,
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

__version__ = "1.0.0"

__all__ = [
    "hlme",
    "hlme_spline",
    "lcmm",
    "multlcmm",
    "multlcmm_likelihood_diagnostic",
    "multlcmm_result_from_fast_parameters",
    "multlcmm_result_from_r_parameters",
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

