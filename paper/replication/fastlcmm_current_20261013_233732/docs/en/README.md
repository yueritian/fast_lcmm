# FastLCMM Documentation

This directory contains the English documentation set for FastLCMM 1.1. FastLCMM is a PyTorch-based implementation of latent class mixed models and latent process mixed models for large-scale longitudinal medical trajectory modeling, with R `lcmm` used as the main reference implementation for public validation.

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

The non-threshold single-marker and multivariate validation lines support the main FastLCMM 1.1 claims. Single-marker `lcmm_thresholds` has formal-scale validation evidence; multivariate `mult_linear_thresholds` is managed as bounded/supplementary thresholds validation.

The methods-paper layer adds true-K K2-K5 model-family checks, four-marker
hidden-label truth recovery, core2 R-like/free optimization benchmarks, and a
full 6017-subject core4 feasibility analysis.

`mult_linear_beta` results are interpreted by separating classification parity, likelihood/link formula agreement, and optimization status. Validation reports use layered fields such as `model_parity`, `classification_parity`, `likelihood_agreement`, `optimization_status`, and `runtime_status`.

## Documentation Scope

The English documentation covers quick use, public APIs, validation protocol, generated data, project structure, and the R wrapper. The root `README.md`, `validation/README.md`, and `r/README.md` remain the main GitHub-facing entry points.
