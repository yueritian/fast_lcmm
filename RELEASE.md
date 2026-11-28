# FastLCMM 1.2.0

Release date: 2026-11-28. Package and import version: `1.2.0`.
Fixed source: [v1.2.0](https://github.com/yueritian/fast_lcmm/tree/v1.2.0).

## Included

- Gaussian and linked single-outcome LCMMs; multivariate common latent-process models.
- CPU and CUDA fitting, multi-start search, retained local solutions, posterior classification and model comparison.
- Multivariate observed-information SE, covariance and intervals for shared random intercepts with linear, beta and I-spline links.
- Weak-information access protection, near-zero spline increment flags, regression-coefficient tests and numerical diagnostics.
- English and Chinese documentation, standalone examples, public data generators, reproduction scripts and aggregate validation evidence.
- Authorized SICdb preprocessing and input verification programs; clinical records and clinical fitted states are obtained separately by authorized users.

## Installation and source identity

Check out `v1.2.0`, then install the source or
`replication/wheels/fast_lcmm-1.2.0-py3-none-any.whl`.
Fitting and inference are part of the same package. Python 3.11 is the tested
replication interpreter; CPU execution requires neither R nor CUDA.

[RELEASE_SOURCE.json](replication/RELEASE_SOURCE.json) binds all 24 Python source
files, including the inference module, and the wheel. `CITATION.cff`, package
metadata and the tag use the same version. The full source/replication archive
has a file manifest and can be verified with `replication/verify_bundle.py`.

## Validation and recorded experiments

The numerical profile includes 13 cross-software references, 30 simulation
candidates, 12 nonlinear protocols, public scale/device experiments and SICdb
hourly computation. Multivariate inference has analytical, finite-difference,
invariance and same-parameter-point lcmm-kernel evidence. Ten saved-model
regressions preserve the numerical arrays; one endpoint is explicitly qualified
as weak information. The author-device unit and installation checks accompany
the source. Independent-device inference acceptance and finite-sample coverage
simulation are separate from these numerical checks.

Each recorded experiment retains its actual source, input, seed, budget,
hardware and timing scope. Historical source/evidence directories and the old
`v1.1.1.dev1` tag remain archival references. The numerical fitting modules and
SE module retain their tested bytes; `__init__.py` changes only its version
assignment. Saved-fit compatibility verifies that precise metadata change and
rejects any numerical source difference.

Use this version for both fitting and inference. Changelog entries and older
manifests describe their original snapshots; they are not alternative install
instructions for the paper.
