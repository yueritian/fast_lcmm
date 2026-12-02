"""Qualified log-coordinate endpoint comparisons; no inference computations."""
import math


POLICY = 'weak_uninformative_exp_log_v1'


def compare_numeric_field(observed, expected, *, field, actual_row, reference_row,
                          actual_status, reference_status, actual_transform,
                          reference_transform):
    import numpy as np

    if not (math.isfinite(observed) and math.isfinite(expected)):
        return dict(accepted=False, scale='original', original_scale_passed=False)
    original_pass = bool(np.isclose(observed, expected, rtol=1e-5, atol=1e-8))
    warnings = lambda row: {value.strip() for value in row.get('parameter_warnings', '').split(';')}
    log_scale = (
        field in {'lower', 'upper'}
        and actual_status == reference_status == 'ok_weak_information'
        and actual_transform == reference_transform == 'exp'
        and actual_row.get('kind') == reference_row.get('kind') == 'free'
        and actual_row.get('interval') == reference_row.get('interval') == 'uninformative'
        and 'large_log_coordinate_uncertainty' in warnings(actual_row)
        and 'large_log_coordinate_uncertainty' in warnings(reference_row)
        and observed > 0 and expected > 0
    )
    left, right = (math.log(observed), math.log(expected)) if log_scale else (observed, expected)
    return dict(accepted=bool(np.isclose(left, right, rtol=1e-5, atol=1e-8)),
                scale='log' if log_scale else 'original', original_scale_passed=original_pass)
