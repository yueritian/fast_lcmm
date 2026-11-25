# Multivariate model-based standard errors

The development module `fast_lcmm.inference_mult` computes observed-information
standard errors after fitting. It uses the saved model parameters and the same
input data, without rerunning the optimizer. The existing fitting entry points
and their default runtime are unchanged.

```python
from fast_lcmm.inference_mult import infer

# fitted is a saved FastMultLCMMResult; data is its original fitted input.
inference = infer(fitted, data, subject="ID")
print(inference.status)
print(inference.diagnostics.get("warnings", []))
if inference.status == "ok":
    print(inference.coef_table())
    covariance = inference.vcov(scale="reported")
    record = inference.to_json()  # JSON-safe dictionary
```

The supported scope is continuous multivariate models with a shared random
intercept, K >= 1, M >= 2, and linear, beta or I-spline links. Inference uses
float64. CPU is the reference path, including for saved GPU fits. Ordinal and
random-slope inference return `unsupported_model`. Legacy models that used
internal outcome standardization need a separate adapter.

## Coordinates and output

`estimated_names`, `raw_values` and `vcov("estimated")` refer to the identified
fitting coordinates, including log scales and I-spline root coefficients.
`names`, `estimates` and `vcov("reported")` refer to the transformed coordinates
displayed in `coef_table()`. Their order is explicit; names include marker and
class indices. The module inverts the full identified information matrix before
extracting any parameter subset.

Latent coefficients and residual SD are on the identified common latent-process
scale. Time coefficients use the saved scaled time: input time divided by
`diagnostics["time_scale"]`. Link parameters describe the supplied outcome
units. Any transformation performed before fitting remains part of the input
definition; the inference module cannot undo unrecorded preprocessing.

Fixed identification parameters have no estimated SE. Class proportions are
derived by the delta method and have a rank-deficient joint covariance because
they sum to one. `vcov("derived")` returns this covariance in `derived_names`
order; that expected rank deficiency does not indicate a failed free-parameter
information matrix.

Intervals use a normal approximation in the fitting coordinates, transformed
for positive scales and squared spline coefficients. Class proportion intervals
use a logit-delta approximation. Ordinary zero-null z tests are omitted for
positive scales, fixed parameters and derived proportions. These are local
model-based approximations conditional on the specified K and selected fit;
they do not incorporate model selection or correct model misspecification.

## Numerical status and resource control

`ok` means the endpoint and numerical information checks passed, with possible
warnings. Inspect `weak_information` and `large_nonlinear_coordinate_uncertainty`
warnings: broad or unstable local-normal intervals can be uninformative even
when a matrix is positive definite. Coverage is not certified by this status.
The coefficient table includes `inference_status` and `inference_warnings` on
each row, so these qualifications survive a standalone CSV export. An `ok`
status with warnings should not be interpreted as an unqualified inference result.

Failures distinguish nonconvergence, input/objective mismatch, lack of
stationarity, numerical protection boundaries, non-finite/indefinite/ill-
conditioned information, unsupported models and resource limits. Failed results
have no covariance or SE table. No ridge, damping, eigenvalue clipping or
pseudoinverse substitutes are used for inference.

Hessians are accumulated over complete analysis units. `chunk_units` limits the
number of units per block; `work_limit` bounds a graph-work proxy rather than
bytes. `timeout_sec` is cooperative at block boundaries. Hard memory/time limits
require an external supervisor; `replication/logged_job.py` is used for the
project's checks. Its logs preserve progress and failed attempts.
`work_limit`, `max_parameters` and `chunk_units` must be positive integers;
`timeout_sec` must be finite and positive, or `None`. Invalid and non-finite
resource options are rejected before a model is restored or evaluated.

## Validation

Portable contracts run with:

```text
python -m pytest tests/test_inference_mult.py -q
```

They include an exact Gaussian ML endpoint constructed from orthogonal factors,
with an independent closed-form full information matrix, rather than optimizer
outputs used as their own reference. They also check parameter identification,
delta transforms, unit-wise information summation, failure states and object
immutability.

`replication/inference/check_saved_inference.py` checks saved fitted models,
finite differences and optional stored R references. For very different
parameter units, `--scaled-differences` uses a diagonal change of coordinates
and effective representable perturbations. This changes derivative checks,
not the fitted model or the inference likelihood.

`check_lcmm_kernel.R` independently differentiates lcmm's actual likelihood at
a fixed exported endpoint. It intercepts the local optimization callback before
optimization, without changing the installed R namespace. This is distinct from
comparing the covariance returned in an older fitted R object. Both forms of
comparison are retained in the development evidence.

This addition has not been released as a new package version. The original
1.1.1.dev1 fitting modules remain unchanged. The Chinese manuscript snapshot of
2026-11-25 includes the inference methods, worked-example SE and validation
results. Final distribution/version integration and the complete submission
replication package still require a separate release check.
