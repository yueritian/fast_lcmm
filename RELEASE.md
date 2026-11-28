# FastLCMM 1.2.0

Released 2026-11-28. Fixed source:
[v1.2.0](https://github.com/yueritian/fast_lcmm/tree/v1.2.0).

## Included

- Gaussian single-outcome and linked latent process models.
- Multivariate common latent process models with marker-specific links.
- CPU/CUDA fitting, multi-start search, retained local solutions and posterior classification.
- Model comparison, predictions and trajectory plots.
- Multivariate observed-information SE, covariance and intervals for shared random intercepts with linear, beta and I-spline links.
- Numerical diagnostics, weak-information handling and regression-coefficient tests.
- English/Chinese documentation, standalone examples and paper replication programs.
- Authorized SICdb input reconstruction and verification programs.

## Install and verify

Check out `v1.2.0`, or install
`replication/wheels/fast_lcmm-1.2.0-py3-none-any.whl`.
Fitting and inference are included in the same package. Python 3.11 is the
tested replication interpreter; CPU execution needs no R or CUDA.

[RELEASE_SOURCE.json](replication/RELEASE_SOURCE.json) records the checksums
of all 24 Python source files and the wheel. Verify the checkout with:

```text
python replication/validate_release.py --out replication_results/release_checks
```

This checks release identity and SE/API/logging contracts without model
fitting. [Replication protocols](replication/README.md) cover model fits and
benchmarks; [evidence](replication/evidence/) preserves the actual source,
inputs, settings and hardware of each recorded experiment.

Saved-fit compatibility allows only the declared version-assignment change
from the earlier fitting source; numerical source changes are rejected.
Historical manifests and tags retain their original identifiers.
