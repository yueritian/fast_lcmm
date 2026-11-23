# 08 Parameterization and Constrained Optimization

FastLCMM reports model parameters on interpretable model scales while optimizing
several constrained parameters on unconstrained internal scales. These
transformations enforce positivity, positive-definite covariance matrices, or
monotone links; they do not change the fitted likelihood model.

## Common latent process identification

For the public multivariate link-based path, each marker is first mapped by its
own link function to a common latent-process scale. The first-class latent
intercept is fixed to 0, while marker link intercepts absorb the location
shift. With a shared random intercept, the latent random-intercept variance is
fixed to 1 for scale identification. Latent fixed effects are returned on this
identified common latent-process scale.

## Internal constraint transformations

| Model quantity | Internal parameterization | Reported quantity |
|---|---|---|
| Marker residual standard deviation | `sigma = exp(log_sigma)` | positive standard deviation |
| Random-effect covariance when estimated | unconstrained lower-triangular entries with exponentiated diagonal | `D = L L^T` |
| Trainable linear-link scale | `exp(log_scale)` | positive scale |
| Beta-link scale | `exp(log_beta4)` | positive `beta4` |
| Beta-link shapes | R `lcmm`-style exponential mapping from `beta1` and `beta2` | positive beta shape parameters used by the link |
| I-spline coefficients after the intercept | `raw_coef^2` | non-negative monotone increments |
| Threshold increments after the first threshold | `raw_delta^2` | ordered thresholds |

Numerical clamps are applied during likelihood evaluation to avoid overflow and
degenerate scales. They are implementation safeguards, not additional public
model parameters.

## Output scale

`MultLCMMResult` exposes residual standard deviations, random-effect covariance,
and link parameters after the relevant constraint transformation. Its
`outcome_intercepts` and `outcome_loadings` fields are compatibility summaries
on the original marker scales after standardization is reversed; the public
link-based `multlcmm` path does not add a second marker-specific
intercept/loading measurement model on top of the marker links. Internal names
such as `log_sigma`, `raw_coef`, and `raw_delta` are implementation details and
are not public fitting arguments.

The link-parameter dictionary retains raw spline and threshold coefficients for
exact reconstruction of the fitted link. Monotone spline increments and ordered
thresholds are obtained by applying the squared-increment rules above.

## Initialization parameter scale

`random_minit` and `lcmm_gridsearch_like` use an `ng=1` model supplied through
`B`. For the R-like full-vector draw, positive quantities are first converted to
their model scale, the start vector is sampled with a seeded PyTorch CPU
`float64` random stream, and the sampled values are mapped back to the internal
optimization scale before the selected device starts optimization. Reproducing
the complete initial vector also requires identical `B`, covariance and data.
The diversified default includes other device-dependent random draws, so the
same seed alone is not a guarantee of identical CPU/CUDA initial vectors.
Controlled timing replays and checks saved tensors; optimizer paths need not
be bitwise identical. The diagnostic `single_cpu_rng_stream` label describes
the intended perturbation stream and is not evidence of cross-device equality.

These transformations affect starting values only. They do not rescale the
observed data, use simulation truth labels, or alter the likelihood evaluated
during fitting.

## Reproducibility implications

- Set `seed` explicitly to reproduce the CPU-generated start sequence.
- Set `dtype="float64"` for strict numerical validation and paper-scale ICU runs.
- Record `B`, `rep`, `maxiter`, `start_strategies`, `optimizer_strategy`,
  `gh_nodes`, `device`, and `dtype` with every benchmark.
- Treat CPU/CUDA agreement as numerical consistency under a stated tolerance,
  not as a requirement for bitwise-identical optimization paths.
