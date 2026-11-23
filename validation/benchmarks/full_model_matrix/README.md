# Full model matrix validation

This block verifies K2-K5 execution, convergence, and class recovery across the
implemented FastLCMM model families. Generated truth labels are removed before
fitting and joined back by subject ID after fitting.

## Covered families

Single-marker: `hlme_random_intercept`, `hlme_random_slope`, `hlme_classmb`,
`lcmm_linear`, `lcmm_beta`, `lcmm_splines`, and `lcmm_thresholds`.

Multivariate: `mult_linear_linear`, `mult_linear_beta`,
`mult_linear_splines`, and `mult_linear_thresholds`.

## Validation protocol

The non-threshold true-K matrix used n=100, 24 planned time points, K2-K5,
`rep=5`, CUDA, and explicit multivariate seed/float64 settings. Multivariate
and single-marker models used a uniform `maxiter=30`. All 12 multivariate
K-by-link cells converged and recovered classes exactly in the controlled DGP.
All 24 single-marker cells also completed under the same iteration budget.

Threshold links were evaluated separately at bounded scale. K5 truth recovery
was not expanded after K4 showed hard-class collapse and sharply increased
runtime. See `true_k_review.md` and `threshold_bounded_review.md`.

The reproducible entry point is `scripts/run_matrix.py`; use
`scripts/summarize_matrix.py` to build the machine summary. Generated data and
run outputs are excluded from version control.
