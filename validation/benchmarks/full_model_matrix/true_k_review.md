# True-K non-threshold validation review

Date: 2026-07-10

## Scope

- generated data with true K matching fitted K for K=2, 3, 4, and 5
- n=100 subjects and 24 planned time points
- six non-threshold single-marker model families
- three non-threshold multivariate model families
- `rep=5`, CUDA where available
- multivariate fits used float64, an explicit seed, and the five documented
  diversified start strategies
- all single-marker and multivariate K2-K5 fits used a uniform `maxiter=30`

Truth labels were excluded from every fitting data frame and were joined back
to model results by subject ID only after fitting.

The machine-generated model-level summary is:

- `validation/reports/full_model_matrix/true_k_n100_nonthreshold/matrix_summary.csv`
- `validation/reports/full_model_matrix/true_k_n100_nonthreshold/matrix_summary.md`

## Review

All 12 multivariate K-by-link fits completed with `conv=1`. The linear, beta,
and splines multivariate models recovered the generated classes exactly at
K=2, 3, 4, and 5 (ARI and aligned accuracy 1.000 in this controlled DGP).

The single-marker matrix completed in all 24 K-by-model cells under the common
30-iteration budget. Fits with fewer iterations are software smoke checks and
are not used for the true-K accuracy conclusions.

## Threshold boundary

A separate bounded thresholds validation used n=40, eight planned time points, and
`rep=1`. The multivariate linear-plus-thresholds model completed with `conv=1`
at true K=2, 3, and 4, but runtime increased from about one minute at K2 to
about four minutes at K4. K4 had valid soft class proportions but did not
assign at least one subject to every class under hard classification.

The true-K5 thresholds run was therefore not launched. Truth-recovery evidence
for multivariate threshold links is bounded at K2-K4. Threshold results are
reported as supplementary software-scope evidence rather than as part of the
primary Gaussian accuracy claim.
