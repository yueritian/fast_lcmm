# 06 Project Structure

Target 1.0 repository layout:

```text
fast_lcmm/
  README.md
  LICENSE
  CITATION.cff
  CONTRIBUTING.md
  pyproject.toml
  requirements.txt
  src/
    fast_lcmm/
  tests/
  validation/
    README.md
    run_validation.py
    benchmarks/
      generated_data/
      synthetic_method_suite/
      multi_marker_suite/
  docs/
    assets/
      logo.png
    en/
      01_quickstart.md
      02_api_reference.md
      03_feature_parity.md
      04_generated_data.md
      05_validation_protocol.md
      06_project_structure.md
      07_r_interface.md
    zh/
      01_quickstart.md
      02_api_reference.md
      03_feature_parity.md
      04_generated_data.md
      05_validation_protocol.md
      06_project_structure.md
      07_r_interface.md
  data/
    README.md
    generated/        # ignored
```

## Repository Root

| Path | Purpose |
|---|---|
| `README.md` | GitHub homepage with logo, overview, quickstart, feature status, and validation entry points |
| `LICENSE` | Apache License 2.0 |
| `CITATION.cff` | GitHub citation metadata |
| `CONTRIBUTING.md` | contribution guide |
| `pyproject.toml` | Python package configuration |
| `requirements.txt` | base pip dependencies |

## Core Package

| Path | Purpose |
|---|---|
| `src/fast_lcmm/_fit.py` | `hlme` |
| `src/fast_lcmm/_lcmm.py` | `lcmm` |
| `src/fast_lcmm/_link.py` | link functions |
| `src/fast_lcmm/_multlcmm.py` | `multlcmm` |
| `src/fast_lcmm/_postfit.py` | post-fit utilities, ARI, EPOCE, Wald, and related functions |
| `src/fast_lcmm/_result.py` | result object |
| `src/fast_lcmm/api.py` | public API aliases |

## Unit Tests

`tests/` contains fast checks for package imports and core behavior. Full R parity validation is handled by `validation/`.

## Validation Programs

`validation/` contains reproducible R-vs-FastLCMM validation programs.

| Path | Purpose |
|---|---|
| `validation/run_validation.py` | unified validation entry point |
| `validation/benchmarks/generated_data/generate_data.py` | public synthetic data generation |
| `validation/benchmarks/synthetic_method_suite/reference.R` | single-marker R reference |
| `validation/benchmarks/synthetic_method_suite/run_fast_lcmm.py` | single-marker FastLCMM runner |
| `validation/benchmarks/multi_marker_suite/reference.R` | multivariate R reference |
| `validation/benchmarks/multi_marker_suite/run_fast_lcmm.py` | multivariate FastLCMM runner |
