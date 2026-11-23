"""Public API aliases for stable fast_lcmm model entry points."""

from . import (
    FastLCMMResult,
    adjusted_rand_index,
    ci_beta,
    epoce,
    WaldMult,
    externVar,
    VarExpl,
    Diffepoce,
    hlme,
    hlme_spline,
    lcmm,
    multlcmm,
    FastMultLCMMResult,
    postprob,
    predict_y,
    summarytable,
    wald_test,
)

__all__ = [
    "FitWarning",
    "FitError",
    "FastLCMMResult",
    "adjusted_rand_index",
    "ci_beta",
    "epoce",
    "WaldMult",
    "externVar",
    "VarExpl",
    "Diffepoce",
    "hlme",
    "hlme_spline",
    "lcmm",
    "multlcmm",
    "FastMultLCMMResult",
    "postprob",
    "predict_y",
    "summarytable",
    "wald_test",
]

from ._selection import FitWarning, FitError
