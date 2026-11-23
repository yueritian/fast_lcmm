"""Tests for the layered validation summary schema."""

from __future__ import annotations

import importlib.util
from pathlib import Path


def _load_schema_module():
    schema_path = Path(__file__).resolve().parents[1] / "validation" / "_summary_schema.py"
    spec = importlib.util.spec_from_file_location("fast_lcmm_validation_summary_schema", schema_path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_validation_summary_contains_layered_fields_for_converged_case():
    schema = _load_schema_module()
    summary = schema.build_validation_summary([
        {
            "method": "lcmm_beta",
            "ng": 2,
            "r_ari": 0.995,
            "r_aligned": 0.998,
            "BIC_diff_fast_minus_R": 0.25,
            "fast_conv": 1,
            "r_conv": 1,
            "fast_time_sec": 12.0,
            "r_time_sec": 40.0,
        }
    ])

    row = summary.iloc[0]
    assert set([
        "model_parity",
        "classification_parity",
        "likelihood_agreement",
        "optimization_status",
        "runtime_status",
    ]).issubset(summary.columns)
    assert row["model_parity"] == "same_model_family"
    assert row["classification_parity"] == "classification_parity"
    assert row["likelihood_agreement"] == "likelihood_agreement"
    assert row["optimization_status"] == "converged"
    assert row["runtime_status"] == "faster_than_R"


def test_mult_linear_beta_discrepancy_is_reported_as_optimization_review():
    schema = _load_schema_module()
    summary = schema.build_validation_summary([
        {
            "method": "mult_linear_beta",
            "ng": 2,
            "r_ari": 1.0,
            "r_aligned": 1.0,
            "BIC_diff_fast_minus_R": 25.0,
            "fast_conv": 1,
            "r_conv": 2,
            "fast_time_sec": 100.0,
            "r_time_sec": 500.0,
        }
    ])

    row = summary.iloc[0]
    assert row["classification_parity"] == "classification_parity"
    assert row["likelihood_agreement"] == "likelihood_or_optimization_discrepancy"
    assert row["optimization_status"] == "local_optimum_review"
    assert row["runtime_status"] == "faster_than_R"
    assert "classification-level parity with optimization-level discrepancy" in row["interpretation"]


def test_runtime_and_partial_classification_statuses_are_distinct():
    schema = _load_schema_module()
    summary = schema.build_validation_summary([
        {
            "method": "hlme_random_slope",
            "ng": 2,
            "r_ari": 0.93,
            "r_aligned": 0.91,
            "BIC_diff_fast_minus_R": 5.0,
            "fast_conv": 1,
            "r_conv": 1,
            "fast_time_sec": 105.0,
            "r_time_sec": 100.0,
        }
    ])

    row = summary.iloc[0]
    assert row["classification_parity"] == "partial_classification_agreement"
    assert row["likelihood_agreement"] == "minor_likelihood_difference"
    assert row["optimization_status"] == "converged"
    assert row["runtime_status"] == "similar_runtime"
