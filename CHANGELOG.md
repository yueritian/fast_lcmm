# Changelog

## 1.2.0 — 2026-11-28

- Publish one version for LCMM fitting, classification, model comparison and multivariate observed-information inference.
- Include weak-information access protection, spline row qualifications, examples, documentation and replication tools.
- Pin installation and citation to v1.2.0; verify the complete source and wheel with RELEASE_SOURCE.json.
- Keep recorded experiments and historical source manifests intact. The version assignment changes; numerical fitting and SE calculations do not.


## Development inference semantics — 2026-11-28

- Distinguish numerically computed weak information with `ok_weak_information`;
  covariance access requires explicit `allow_weak=True` in that state.
- Keep squared-spline increment SE on the reported scale, and flag intervals
  whose root-coordinate interval includes zero. Preserve row qualifications in exports.
- Default zero-null tests to regression coefficients; add a Newton diagnostic
  without changing convergence checks, Hessians, covariance solves or fitting modules.
- Adapt saved-model diagnostics and documentation; no new tag or version is implied.

## Development after 1.1.1.dev1 — 2026-11-25

- Add a separate multivariate observed-information inference module, covering
  shared random intercepts and continuous linear, beta and I-spline links.
- Report full covariance, transformed SE and intervals, derived class proportions
  and numerical warnings. No fitting implementation or budget is changed.
- Reject invalid inference resource options and retain warnings in exported tables.
- Connect the public two-marker example and English/Chinese guides to inference.
- Make timing-input preparation public by default; require explicit authorized
  inputs for SICdb. Preserve the earlier benchmark protocols and results.
- Keep v1.1.1.dev1 and its wheel as historical fitting references. This development
  checkout is identified by Git commit and DEVELOPMENT_SOURCE.json; no new PyPI
  release or replacement tag is implied.

## 1.1.1.dev1 paper baseline — 2026-11-23

- Publish the validated engine and paper replication entry points together under
  tag `v1.1.1.dev1`; preserve the 20 engine hashes and the previously tested wheel.
- Include independent-device evidence and the repaired logging-test dependency.
- Update CPU-first installation, capability, replication and citation documentation.
- Keep restricted records, local runs, manuscript drafts and old export ZIPs out
  of the Git snapshot. Preserve source/input bytes across checkouts.
- This packaging/documentation update does not rerun the paper benchmarks or R.

## 1.1.1.dev1 — 2026-10-24

- Certify beta precision in the exact returned canonical parameters, retaining the original score, curvature and likelihood tolerances.
- Schedule existing bounded Newton/L-BFGS work and weak-direction search damping without enlarging the declared optimizer budgets.
- Allow a later valid precision certificate to recover a historical search error while preserving its diagnostics and rechecking score/posterior.
- Add14 focused tests and an explicit current-release nonlinear replication route; retain historical inputs, references and archived engines.
- Provide a matching1.1.1.dev1 wheel and separate current/historical integrity manifests.


All notable user-facing changes are documented here.

## 1.1.1.dev0 - 2026-10-05 (unreleased; first-paper continuous validation completed)

- Corrected single-outcome LCMM identification and estimated default class priors.
- Corrected HLME loglik/AIC/BIC to the original outcome scale, without a second
  scale correction in reference comparisons.
- Parse degree from fixed effects; `mixture=None` makes all fixed terms
  class-specific. Reject partial mixtures, additional fixed covariates,
  orthogonal poly(), unsupported LCMM correlation and ordinal slopes.
- Restore time units in random-slope covariance; identify multivariate slopes
  by fixing the first latent variance and count free covariance parameters.
- Require likelihood stability and a finite maximum absolute score <=1e-4 for
  convergence; retain returned-state diagnostics.
- Save complete fitted states. Compute connected, identified observed information
  and reject invalid curvature; use full fixed-effect covariance for Wald tests.
- Correct raw-time predictions, unseen-subject priors, inverse marker links,
  multivariate marker output and natural-spline batch-dependent normalization.
- Correct bootstrap model construction, verbosity independence, alignment and
  preservation of Gaussian correlation. Unsupported spline bootstrap/B is rejected.
- EPOCE keeps nuisance parameters; incomplete legacy states fail explicitly.
- Share differentiable marker transformations across classes and link
  initialization across starts; index bootstrap subjects once and reuse plot
  predictions. Preserve dtype/device when preparing link ranges and knots.
- Preserve the highest finite likelihood state within a start and expose
  bootstrap success/failure diagnostics even when verbose=False.
- Added statistical regression cases. On 2026-10-05, all 31 existing tests
  and two new guard-recovery/parameter-budget tests passed after precision fixes; numerical validation
  completed within the first-paper continuous scope. Multivariate beta
  optimization remains unresolved; ordinal cases were not numerically rerun.
- Added `dtype` to single-outcome `hlme` and `lcmm`; `auto` defaults to
  float64, with explicit float32 available. Bootstrap retains fitted precision.
  Tightened inner float64 LBFGS change tolerance and retain initial likelihoods.
- Add a bounded end-stage polish for float64 multivariate linear-link random
  intercept fits (at most 64 identified coordinates). Recover guarded scales,
  scale the optimizer objective by subjects and use positive-information Newton
  steps while retaining the original total-score threshold and likelihood.
  Preserve failed diagnostics; this step does not calculate standard errors.
- Validation tasks have isolated stdout/stderr, resource telemetry, atomic
  status records and completed-start SICDB checkpoints; cached R references
  are reused without starting R.
- Eight continuous R anchors meet strict agreement; all four hourly SICDB
  full-cohort K=2–5 searches converge. Clean simulation replay completes
  30 candidates (23 converge), with generating K/conv=1/ARI=1 in all nine datasets.
- Retained-vector CPU/GPU comparisons expose slower GPU search in n=300
  and a 2.31-fold full-cohort search ratio in one five-start pair; the
  fixed-parameter full-cohort kernel ratio is 3.71. Timing scopes remain distinct.
- Current initialization includes some device-dependent random draws;
  same seed alone does not ensure identical CPU/CUDA vectors. Controlled
  benchmark drivers replay and verify saved initial tensors explicitly.
- Updated Chinese/English Markdown manuscripts, aggregate tables and editable
  scientific figures; retained all earlier failures, checkpoints and logs.

Historical correction: the 1.1.0 equal-prior/R-default claim below was incorrect.
R's default estimates K-1 contrasts. This development version corrects that
behavior. Current Markdown results and figures have been updated; historical
DOCX/PDF manuscript exports remain unsynchronized.

## 1.1.0 - 2026-07-13

### Added

- Added explicit `seed` arguments to `hlme()`, `lcmm()`, and `multlcmm()`.
- Added `dtype` control for `multlcmm()` with `auto`, `float32`, and `float64`
  modes.
- Added per-start optimization diagnostics, including the requested and
  effective start strategies, seed, dtype, likelihood trace, class proportions,
  and selection status.
- Extended the R `reticulate` wrapper to forward `B`, `start_strategies`,
  `optimizer_strategy`, `gh_nodes`, `dtype`, and `seed`.
- Added reproducible K=2 R-reference validation, K=2-5 true-class simulations,
  bounded threshold-link checks, and an ICU-scale multivariate showcase.

### Changed

- Replaced arithmetic per-repetition seeds with one caller-seeded CPU float64
  random stream. Initialization draws are generated on CPU and transferred to
  the requested device for reproducible start sequences.
- When a one-class `B` model is supplied to `multlcmm()`, the default repeated
  starts now cycle through `trajectory_kmeans`, `residual_quantile`,
  `time_slope`, `link_mean`, and `random_minit`. `rep>=5` covers one complete
  cycle. This can select a different, higher-likelihood basin than the 1.0
  random-minit-only behavior.
- Initialization of single-marker models from `B` now permits unequal class
  sizes; nonlinear `lcmm()` grouping is performed on the active link scale.
- `lcmm()` without `classmb` uses equal prior class probabilities, matching the
  corresponding R `lcmm` parameterization and BIC parameter count.
- `multlcmm()` selects the highest-likelihood admissible candidate and reports
  its convergence state instead of preferring a lower-likelihood converged
  candidate.
- Corrected the Gaussian normalization term in multivariate threshold-link
  likelihood evaluation so it does not depend on the number of latent classes.
- Removed model-specific beta-link iteration caps and refinements; the requested
  `maxiter` is now applied uniformly across supported multivariate links.

### Upgrade notes

- The documented 1.0 model entry points and result classes remain available.
- `multlcmm_likelihood_diagnostic()`,
  `multlcmm_result_from_fast_parameters()`, and
  `multlcmm_result_from_r_parameters()` are internal validation helpers and are
  no longer exported from the package root or `fast_lcmm.api`.
- Users who require the exact 1.0 multivariate initialization behavior should
  pass `start_strategies="random_minit"` explicitly together with `B`.

## 1.0.0

- Initial public release of the FastLCMM Python package.
