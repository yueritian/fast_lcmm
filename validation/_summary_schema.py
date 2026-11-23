from __future__ import annotations

import math
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd


CLASSIFICATION_STRICT = 0.99
CLASSIFICATION_PARTIAL = 0.90
BIC_CLOSE = 2.0
BIC_REVIEW = 10.0


def _finite(value) -> bool:
    try:
        return math.isfinite(float(value))
    except Exception:
        return False


def _num(row: pd.Series, name: str, default=np.nan) -> float:
    if name not in row or pd.isna(row[name]):
        return default
    try:
        return float(row[name])
    except Exception:
        return default


def _classification_status(row: pd.Series) -> str:
    ari = _num(row, "r_ari")
    aligned = _num(row, "r_aligned")
    if not _finite(ari) and not _finite(aligned):
        return "not_evaluated"
    best = max(v for v in [ari, aligned] if _finite(v))
    if best >= CLASSIFICATION_STRICT:
        return "classification_parity"
    if best >= CLASSIFICATION_PARTIAL:
        return "partial_classification_agreement"
    return "classification_discrepancy"


def _likelihood_status(row: pd.Series) -> str:
    diff = abs(_num(row, "BIC_diff_fast_minus_R"))
    if not _finite(diff):
        return "not_evaluated"
    if diff <= BIC_CLOSE:
        return "likelihood_agreement"
    if diff <= BIC_REVIEW:
        return "minor_likelihood_difference"
    return "likelihood_or_optimization_discrepancy"


def _optimization_status(row: pd.Series, classification_status: str, likelihood_status: str) -> str:
    fast_conv = row.get("fast_conv", np.nan)
    r_conv = row.get("r_conv", np.nan)
    method = str(row.get("method", ""))
    fast_diff = abs(_num(row, "BIC_diff_fast_minus_R"))
    r_param_diff = abs(_num(row, "BIC_diff_fast_under_R_params_minus_R"))
    fast_ok = str(fast_conv) in {"1", "1.0"} or fast_conv == 1
    r_ok = pd.isna(r_conv) or str(r_conv) in {"1", "1.0"} or r_conv == 1
    if likelihood_status == "likelihood_agreement":
        if fast_ok and r_ok:
            return "converged"
        if fast_ok and not r_ok:
            return "fast_converged_r_review"
        if not fast_ok and r_ok:
            return "fast_optimization_review"
        return "optimization_review"
    if (
        classification_status == "classification_parity"
        and _finite(fast_diff)
        and _finite(r_param_diff)
        and likelihood_status == "minor_likelihood_difference"
        and fast_diff <= BIC_REVIEW
        and r_param_diff <= BIC_REVIEW
    ):
        return "minor_optimization_residual"
    if method == "mult_linear_beta" and classification_status == "classification_parity" and likelihood_status == "likelihood_or_optimization_discrepancy":
        return "local_optimum_review"
    if fast_ok and r_ok:
        return "converged"
    if fast_ok and not r_ok:
        return "fast_converged_r_review"
    if not fast_ok and r_ok:
        return "fast_optimization_review"
    return "optimization_review"


def _runtime_status(row: pd.Series) -> str:
    fast_time = _num(row, "fast_time_sec")
    r_time = _num(row, "r_time_sec")
    if not _finite(fast_time) or not _finite(r_time) or fast_time <= 0:
        return "not_evaluated"
    if fast_time < r_time:
        return "faster_than_R"
    if abs(fast_time - r_time) / max(r_time, 1e-12) <= 0.05:
        return "similar_runtime"
    return "slower_than_R"


def build_validation_summary(rows: Iterable[dict] | pd.DataFrame) -> pd.DataFrame:
    df = pd.DataFrame(rows).copy()
    if df.empty:
        return df
    records = []
    for _, row in df.iterrows():
        classification_status = _classification_status(row)
        likelihood_status = _likelihood_status(row)
        optimization_status = _optimization_status(row, classification_status, likelihood_status)
        runtime_status = _runtime_status(row)
        method = row.get("method", "")
        note = row.get("note", "")
        if method == "mult_linear_beta" and optimization_status == "local_optimum_review":
            note = (
                "classification-level parity with optimization-level discrepancy; "
                "R-parameter likelihood diagnostics should be reported separately when available"
            )
        records.append({
            "method": method,
            "ng": row.get("ng", np.nan),
            "model_parity": "same_model_family",
            "classification_parity": classification_status,
            "likelihood_agreement": likelihood_status,
            "optimization_status": optimization_status,
            "runtime_status": runtime_status,
            "r_ari": row.get("r_ari", np.nan),
            "r_aligned": row.get("r_aligned", np.nan),
            "BIC_diff_fast_minus_R": row.get("BIC_diff_fast_minus_R", np.nan),
            "fast_time_sec": row.get("fast_time_sec", np.nan),
            "r_time_sec": row.get("r_time_sec", np.nan),
            "interpretation": note,
            "optimization_notes": row.get("optimization_notes", ""),
        })
    return pd.DataFrame(records)


def write_validation_tables(out: str | Path, rows: Iterable[dict] | pd.DataFrame, rep_rows: Iterable[dict] | None = None) -> None:
    out = Path(out)
    df = pd.DataFrame(rows).copy()
    if df.empty:
        return

    build_validation_summary(df).to_csv(out / "validation_summary.csv", index=False)

    classification_cols = [
        "method", "ng", "generated_ari", "generated_aligned",
        "r_ari", "r_aligned", "classification_note",
    ]
    fit_cols = [
        "method", "ng", "fast_loglik", "r_loglik", "fast_BIC", "r_BIC",
        "BIC_diff_fast_minus_R", "fast_conv", "r_conv",
        "fast_loglik_under_R_params", "fast_BIC_under_R_params",
        "BIC_diff_fast_under_R_params_minus_R",
        "likelihood_diagnostic", "thresholds_interpretation",
        "optimizer_strategy", "start_strategy", "optimization_notes",
    ]
    runtime_cols = ["method", "ng", "fast_time_sec", "r_time_sec", "speedup_fast_vs_R"]

    class_df = df.reindex(columns=[c for c in classification_cols if c in df.columns])
    fit_df = df.reindex(columns=[c for c in fit_cols if c in df.columns])
    runtime_df = df.reindex(columns=[c for c in runtime_cols if c in df.columns])
    if "speedup_fast_vs_R" not in runtime_df.columns and {"fast_time_sec", "r_time_sec"}.issubset(df.columns):
        runtime_df = runtime_df.copy()
        runtime_df["speedup_fast_vs_R"] = df["r_time_sec"] / df["fast_time_sec"]

    class_df.to_csv(out / "classification_summary.csv", index=False)
    fit_df.to_csv(out / "fit_statistics_summary.csv", index=False)
    runtime_df.to_csv(out / "runtime_summary.csv", index=False)

    if rep_rows is not None:
        pd.DataFrame(rep_rows).to_csv(out / "rep_loglik_trace.csv", index=False)
