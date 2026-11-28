# Development snapshot and paper baseline

## Inference interface revision — 2026-11-28

Weak information has a separate `ok_weak_information` state. Covariance access
requires explicit diagnostic opt-in; squared-spline increments retain their
reported-scale SE with a near-zero row flag. Regression coefficients have the
default zero-null z/p output, and a Newton diagnostic is recorded separately.
These changes preserve the Hessian and covariance calculations and all 20
fitting modules. Version/tag assignment remains a separate release step.

## Development checkout — 2026-11-25

This checkout adds `fast_lcmm.inference_mult` and its documented examples/tests.
It retains the version number `1.1.1.dev1` until a separate versioned release.
Use the Git commit and `replication/DEVELOPMENT_SOURCE.json` to identify this
snapshot; the old tag and wheel do not contain the new inference module.

The fitting modules match the baseline below. SE is a post-fit calculation,
so the earlier fitting and performance measurements are not rerun or relabeled
as new experiments. The new module has analytical, finite-difference and
same-point lcmm-kernel checks. A weak-information result retains its warnings;
the checks do not establish finite-sample coverage.

## Paper baseline: v1.1.1.dev1

Date: 2026-11-23. Package/import version: `1.1.1.dev1`.

This tag identifies the statistical engine validated for the methods paper.
The 20 hashes in
[`replication/CURRENT_RELEASE_SOURCE.json`](replication/CURRENT_RELEASE_SOURCE.json)
are unchanged. This update packages work completed since the previous GitHub
commit without changing likelihoods, optimization budgets or convergence rules.

## Included

- Gaussian, single-outcome linked and multivariate continuous models; reviewed
  precision certification, candidate selection and retained-mode support.
- Current-source public replication, generated inputs, immutable public reference
  drivers and aggregate evidence.
- CPU-only and optional CUDA profiles, per-job logs, bounded resources and
  provenance-checked continuation.
- Standalone authorized SICdb raw preprocessing and canonical input verification.
- The repaired logging-test dependency and complete 16-test delivery profile.
- Updated installation, capability, API and citation documentation. Checkout
  preserves source/input bytes through `.gitattributes`.

## Recorded validation

Coverage includes 13 numerical references, 30 simulation candidates, 12 nonlinear
protocols, five public-scale candidates, same-start device comparisons, 21 small
real-data protocols and six full-data endpoints. The independent device repeated
the public profiles and accepted the repaired distribution. Each protocol retains
its actual input, source, seed, budget, hardware and timing scope.

Historical paired timings stay with their original runs. Delivery tests verify
logging/resources/recovery and do not count as new statistical experiments.
Restricted patient records and clinical fitted states remain local.

## Software citation

FastLCMM, version 1.1.1.dev1, paper baseline (2026-11-23).
https://github.com/yueritian/fast_lcmm/tree/v1.1.1.dev1

The annotated tag and source manifest identify the snapshot. `CITATION.cff`
provides citation metadata; no manuscript DOI or PyPI release is implied.
