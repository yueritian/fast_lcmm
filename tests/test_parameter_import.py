"""Internal audit imports must preserve every coefficient or fail explicitly."""
import numpy as np
import pandas as pd
import pytest

from fast_lcmm._multlcmm import multlcmm_result_from_fast_parameters, multlcmm_result_from_r_parameters


def parameter_rows(degree=3, ng=2, time_label='Visit'):
    rows = {}
    for k in range(ng):
        for j in range(degree+1):
            label = 'intercept' if j == 0 else time_label if j == 1 else f'{time_label}^{j}'
            rows[f'latent_fixef class{k+1} {label}'] = float(10*k+j)
        rows[f'proportion {k+1}'] = 1./ng
    for m in range(2):
        for name, value in [('outcome_intercept', 0.), ('outcome_loading', 1.), ('stderr', .7)]:
            rows[f'{name} {m+1}'] = value
        rows[f'link {m+1} linear intercept'] = 0.
        rows[f'link {m+1} linear scale'] = 1.
    rows['ranef_var [1,1]'] = 1.
    return rows


def write_rows(path, rows):
    pd.DataFrame([{'parameter': key, 'estimate': value} for key, value in rows.items()]).to_csv(path, index=False)


@pytest.mark.parametrize('degree,ng', [(1, 1), (2, 2), (3, 2), (5, 3)])
@pytest.mark.parametrize('time_label', ['Visit', 'Time'])
def test_import_preserves_all_supported_powers_and_custom_outcome_names(tmp_path, degree, ng, time_label):
    path = tmp_path/'parameters.csv'
    write_rows(path, parameter_rows(degree, ng, time_label))
    formula = f'MarkerA + MarkerB ~ poly(Visit, {degree}, raw=TRUE)'
    result = multlcmm_result_from_fast_parameters(path, ng=ng, fixed_formula=formula)
    expected = [[10*k+j for j in range(degree+1)] for k in range(ng)]
    np.testing.assert_array_equal(result.latent_fixef, expected)
    assert result.outcomes == ['MarkerA', 'MarkerB']
    assert result.fixed_formula == formula


@pytest.mark.parametrize('mutation', ['missing', 'extra', 'unknown', 'nonfinite', 'mixed_link'])
def test_import_never_silently_discards_or_fabricates_parameters(tmp_path, mutation):
    rows = parameter_rows()
    if mutation == 'missing': del rows['latent_fixef class2 Visit^3']
    elif mutation == 'extra': rows['latent_fixef class1 Visit^4'] = 7.
    elif mutation == 'unknown': rows['unused_covariate'] = 7.
    elif mutation == 'nonfinite': rows['stderr 1'] = np.nan
    else: rows['link 1 beta beta1'] = 0.
    path = tmp_path/'parameters.csv'; write_rows(path, rows)
    with pytest.raises(ValueError):
        multlcmm_result_from_fast_parameters(path, fixed_formula='MarkerA + MarkerB ~ poly(Visit, 3, raw=TRUE)')


def test_import_requires_explicit_formula_and_rejects_duplicate_rows(tmp_path):
    path = tmp_path/'parameters.csv'; write_rows(path, parameter_rows())
    with pytest.raises(ValueError, match='explicit fixed_formula'):
        multlcmm_result_from_fast_parameters(path)
    with path.open('a', encoding='utf-8') as stream:
        stream.write('stderr 1,0.7\n')
    with pytest.raises(ValueError, match='duplicate'):
        multlcmm_result_from_fast_parameters(path, fixed_formula='MarkerA + MarkerB ~ poly(Visit, 3, raw=TRUE)')


def test_r_import_uses_explicit_formula_names_without_running_r(tmp_path):
    rows = {'Visit class1': 2., 'I(Visit^2) class1': 3., 'intercept class2': 1.,
        'Visit class2': 4., 'I(Visit^2) class2': 5., 'intercept class1': .2,
        'std.err 1': .7, 'std.err 2': .8, 'Linear 1': 0., 'Linear 2': 1.,
        'Beta1': 0., 'Beta2': 0., 'Beta3': 0., 'Beta4': .1}
    path = tmp_path/'r_parameters.csv'; write_rows(path, rows)
    result = multlcmm_result_from_r_parameters(path,
        fixed_formula='MarkerA + MarkerB ~ Visit + I(Visit^2)')
    np.testing.assert_array_equal(result.latent_fixef, [[0., 2., 3.], [1., 4., 5.]])
    assert result.outcomes == ['MarkerA', 'MarkerB']
    with pytest.raises(NotImplementedError, match='degree two'):
        multlcmm_result_from_r_parameters(path, fixed_formula='MarkerA + MarkerB ~ Visit')


@pytest.mark.parametrize('alias_scale', [.1, .2])
def test_beta_scale_alias_must_agree_with_beta4(tmp_path, alias_scale):
    rows = parameter_rows()
    rows.pop('link 2 linear intercept'); rows.pop('link 2 linear scale')
    for key, value in [('beta1', 0.), ('beta2', 0.), ('beta3', 0.), ('beta4', .1), ('scale', alias_scale)]:
        rows[f'link 2 beta {key}'] = value
    path = tmp_path/'parameters.csv'; write_rows(path, rows)
    controls = dict(fixed_formula='MarkerA + MarkerB ~ poly(Visit, 3, raw=TRUE)')
    if alias_scale == .1:
        result = multlcmm_result_from_fast_parameters(path, **controls)
        assert result.link_params[1]['beta4'] == alias_scale
    else:
        with pytest.raises(ValueError, match='Conflicting beta scale'):
            multlcmm_result_from_fast_parameters(path, **controls)
