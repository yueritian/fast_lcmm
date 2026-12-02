# Multivariate model-based standard errors

FastLCMM 1.2.1 includes `fast_lcmm.inference_mult`, which computes observed-information
standard errors after fitting. It uses the saved model parameters and the same
input data, without rerunning the optimizer.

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
link nuisance parameters, positive scales, fixed parameters and derived proportions.
Zero-null z/p output defaults to latent and membership regression coefficients. These are local
model-based approximations conditional on the specified K and selected fit;
they do not incorporate model selection or correct model misspecification.

The information matrix is diagonally normalized, solved with symmetric
pivoting and transformed back to the fitting coordinates. Its residual
certificate is evaluated on the covariance actually returned.

## Numerical status and resource control

`ok` means the endpoint and numerical information checks passed without the
global weak-information flags below. `ok_weak_information` means the numerical
solve completed but a normalized information condition number above `1e8` or
a log-coordinate variance above `1` calls for qualified interpretation.
These are conservative software warning rules, not statistical identifiability
tests or coverage guarantees. Log-coordinate variance is dimensionless; the
same variance cutoff is not applied to marker-dependent spline root coordinates.
In the weak state, `vcov()` raises by default. Diagnostic access requires
`vcov(allow_weak=True)` and retains the original covariance without regularization.
`coef_table()` and `to_json()` preserve the weak state and numerical results;
large-log-uncertainty rows have `interval="uninformative"` and a parameter warning.
The coefficient table includes `inference_status` and `inference_warnings` on
each row, so these qualifications survive a standalone CSV export.
`parameter_warnings` flags a squared spline increment when its root-coordinate
interval contains zero at the requested confidence level. Its SE remains the
delta approximation on the reported squared-increment scale, identified by
`SE_method="delta_reported_scale"`; it is never replaced by a root-scale SE.
The squared interval has lower bound zero in that case. A row-specific warning
does not assert that every parameter is uninformative.

`newton_decrement_squared` reports `g.T @ covariance @ g` after a successful solve,
as a diagnostic invariant to linear coordinate scaling; it is not a new gate.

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
comparison are retained in the validation evidence.

The beta link differentiates a numerically truncated continued fraction. The
finite-difference and lcmm-kernel checks validate the recorded representative
endpoints, not every possible extreme shape parameter configuration.

Install the `v1.2.1` source or wheel for fitting and inference together.
The complete source is identified by
[RELEASE_SOURCE.json](../replication/RELEASE_SOURCE.json).
