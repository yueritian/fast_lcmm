# Paper baseline: v1.1.1.dev1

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
