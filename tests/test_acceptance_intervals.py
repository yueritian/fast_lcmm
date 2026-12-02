"""Acceptance policy must not bypass ordinary or upstream numeric comparisons."""
from pathlib import Path
import importlib.util
from copy import deepcopy
import math

import pytest


MODULE_PATH = Path(__file__).resolve().parents[1] / 'replication/acceptance_intervals.py'
SPEC = importlib.util.spec_from_file_location('acceptance_interval_policy', MODULE_PATH)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def compare(observed=None, expected=None, **changes):
    row = dict(kind='free', interval='uninformative',
               parameter_warnings='large_log_coordinate_uncertainty')
    options = dict(field='upper', actual_row=row.copy(), reference_row=row.copy(),
                   actual_status='ok_weak_information', reference_status='ok_weak_information',
                   actual_transform='exp', reference_transform='exp')
    options.update(changes)
    return MODULE.compare_numeric_field(math.exp(500.00006) if observed is None else observed,
        math.exp(500.) if expected is None else expected, **options)


@pytest.mark.parametrize('field', ['lower', 'upper'])
def test_qualified_endpoints_use_log_coordinates_with_the_same_numeric_tolerances(field):
    result = compare(field=field)
    assert result == dict(accepted=True, scale='log', original_scale_passed=False)


@pytest.mark.parametrize('change', [
    {'actual_status': 'ok'}, {'reference_status': 'ok'},
    {'actual_transform': 'identity'}, {'reference_transform': 'square'},
    {'actual_row': dict(kind='free', interval='normal', parameter_warnings='large_log_coordinate_uncertainty')},
    {'reference_row': dict(kind='free', interval='normal', parameter_warnings='large_log_coordinate_uncertainty')},
    {'actual_row': dict(kind='free', interval='uninformative', parameter_warnings='')},
    {'reference_row': dict(kind='free', interval='uninformative', parameter_warnings='')},
    {'actual_row': dict(kind='fixed', interval='uninformative', parameter_warnings='large_log_coordinate_uncertainty')},
    {'reference_row': dict(kind='derived', interval='uninformative', parameter_warnings='large_log_coordinate_uncertainty')},
])
def test_missing_qualification_cannot_enable_log_comparison(change):
    assert compare(**change) == dict(accepted=False, scale='original', original_scale_passed=False)


@pytest.mark.parametrize('field', ['estimate', 'SE'])
def test_estimates_and_se_keep_the_original_scale_even_for_weak_parameters(field):
    assert not compare(field=field)['accepted']


def test_large_log_difference_is_still_rejected():
    assert not compare(observed=math.exp(500.1))['accepted']


def test_tiny_endpoint_is_not_hidden_by_original_absolute_tolerance():
    result = compare(observed=math.exp(-499.9), expected=math.exp(-500.), field='lower')
    assert result == dict(accepted=False, scale='log', original_scale_passed=True)


@pytest.mark.parametrize('observed,expected', [(0., 0.), (-1., -1.)])
def test_nonpositive_endpoints_retain_original_comparison(observed, expected):
    assert compare(observed=observed, expected=expected)['scale'] == 'original'


@pytest.mark.parametrize('observed,expected', [(float('inf'), float('inf')), (float('nan'), 1.)])
def test_nonfinite_endpoints_are_never_accepted(observed, expected):
    assert not compare(observed=observed, expected=expected)['accepted']


def full_comparison(monkeypatch):
    monkeypatch.syspath_prepend(str(MODULE_PATH.parent))
    spec = importlib.util.spec_from_file_location('packaged_acceptance_runner',
                                                 MODULE_PATH.with_name('device_acceptance_runner.py'))
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    reference = dict(status='ok_weak_information', estimated_names=['raw'], reported_names=['positive'],
                     derived_names=['pi'], coordinate_transforms=['exp'], estimated_values=[1.],
                     estimated_covariance=[[1.]], reported_covariance=[[1.]], derived_covariance=[[1.]],
                     coefficients=[dict(parameter='positive', kind='free', estimate=1., SE=1.,
                        lower=math.exp(-500.), upper=math.exp(500.), interval='uninformative',
                        parameter_warnings='large_log_coordinate_uncertainty', SE_method='delta_reported_scale')])
    actual = deepcopy(reference)
    actual['coefficients'][0]['upper'] = math.exp(500.00006)
    return runner, actual, reference


def test_full_comparison_records_original_scale_failure_without_changing_reference(monkeypatch):
    runner, actual, reference = full_comparison(monkeypatch)
    before = deepcopy(reference)
    result = runner.compare_inference(actual, reference)
    assert result['passed'] and reference == before
    assert result['acceptance_policy'] == MODULE.POLICY
    assert len(result['log_interval_comparisons']) == 2
    assert sum(not value['original_scale_passed'] for value in result['log_interval_comparisons']) == 1


@pytest.mark.parametrize('upstream', ['covariance', 'SE'])
def test_full_comparison_rejects_upstream_failure(monkeypatch, upstream):
    runner, actual, reference = full_comparison(monkeypatch)
    if upstream == 'covariance':
        actual['estimated_covariance'][0][0] = 1.01
    else:
        actual['coefficients'][0]['SE'] = 1.01
    with pytest.raises(AssertionError):
        runner.compare_inference(actual, reference)


def test_full_comparison_keeps_missing_endpoint_pattern(monkeypatch):
    runner, actual, reference = full_comparison(monkeypatch)
    reference['coefficients'][0]['upper'] = None
    with pytest.raises(AssertionError):
        runner.compare_inference(actual, reference)
