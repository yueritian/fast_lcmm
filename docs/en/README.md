# FastLCMM Documentation

This documentation describes the development checkout after `v1.1.1.dev1`. Fitting retains the validated baseline; multivariate observed-information inference is an additive module. Record the Git commit for this checkout; the baseline tag is unchanged.

Suggested reading order:

1. [Quick Start](01_quickstart.md): installation, minimal examples, and common validation commands.
2. [API Reference](02_api_reference.md): `hlme()`, `lcmm()`, `multlcmm()`, and post-fit utilities.
3. [Feature Parity and Validation Layers](03_feature_parity.md): supported scope and layered validation fields.
4. [Generated Data](04_generated_data.md): public validation data generation and data-boundary rules.
5. [Validation Protocol](05_validation_protocol.md): single-marker, multivariate, K-selection, and thresholds validation.
6. [Project Structure](06_project_structure.md): repository layout and public artifact boundaries.
7. [R Interface](07_r_interface.md): using FastLCMM from R through `reticulate`.
8. [Parameterization](08_parameterization.md): model scale, constrained optimization, and reproducible start-vector transformations.

## Status Summary

The current continuous paper profile includes 13 numerical references, 30
simulation candidates and 12 nonlinear protocols, plus public scale and matched
device comparisons. The independent-device reproduction and 16 delivery tests
passed. Implemented ordinal interfaces are separate from this continuous profile.
Historical validation suites retain their original protocols and reference records.

## Documentation Scope

The English documentation covers quick use, public APIs, validation protocol, generated data, project structure, and the R wrapper. The root `README.md`, `validation/README.md`, and `r/README.md` remain the main GitHub-facing entry points.

## Multivariate inference

See [standard errors and covariance](../multivariate_inference.md) and the [standalone example](../../paper/examples/two_marker_example.py).
