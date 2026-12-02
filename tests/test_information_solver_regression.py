"""Regression for the public ill-conditioned information matrix from device acceptance."""
import json
from pathlib import Path

import numpy as np

from fast_lcmm.inference_mult import _covariance, _information_qualifications


def test_weak_information_covariance_is_symmetric_and_meets_original_residual_gate():
    fixture = Path(__file__).with_name('fixtures')/'weak_information_matrix.json'
    information = np.array(json.loads(fixture.read_text('utf-8'))['information'])
    before = information.copy()
    status, covariance, certificate = _covariance(information)
    assert status == 'ok'
    np.testing.assert_array_equal(information, before)
    np.testing.assert_array_equal(covariance, covariance.T)
    assert np.isfinite(covariance).all() and np.all(np.diag(covariance) > 0)
    scale = 1/np.sqrt(np.abs(np.diag(information)))
    normalized = scale[:, None]*information*scale[None, :]
    normalized = (normalized+normalized.T)/2
    returned_inverse = covariance/scale[:, None]/scale[None, :]
    residual = np.linalg.norm(normalized@returned_inverse-np.eye(len(information)), ord=np.inf)
    assert residual <= 1e-6
    assert certificate['normalized_solve_residual'] == residual
    assert certificate['ridge'] == certificate['damping'] == 0
    qualified = _information_qualifications(certificate, ['identity']*len(information),
                                          covariance, [str(i) for i in range(len(information))])
    assert any('weak_information:' in warning for warning in qualified['warnings'])
