<p align="center">
  <img src="docs/assets/logo.png" alt="FastLCMM logo" width="520">
</p>

# FastLCMM

> Local development snapshot: **1.1.1.dev0**, edited on 2026-10-05. Statistical
> correctness fixes await execution-based validation. Benchmark tables describe
> archived runs, not this revision. See the
> [fix and validation-status report](docs/reviews/fix_report_20261005.md).

## Version 1.1

FastLCMM 1.1 strengthens repeated-start optimization and reproducibility while
keeping the public `hlme()`, `lcmm()`, and `multlcmm()` entry points compatible
with 1.0. Highlights include explicit seeds, a shared CPU float64 initialization
stream, diversified multivariate starts from a one-class model, explicit
multivariate `dtype`, richer optimization diagnostics, and expanded K=2-5
validation. See [CHANGELOG.md](CHANGELOG.md) for behavioral details and upgrade
notes.

FastLCMM is a GPU-accelerated statistical computing framework for large-scale
longitudinal medical trajectory modeling. The package implements latent class
mixed models and latent process mixed models with PyTorch tensor operations,
and uses R `lcmm` as a reference implementation for model-level,
classification-level, fit-statistic, and runtime validation.

FastLCMM is designed as an independent PyTorch/GPU implementation under the
same statistical modeling framework, with R `lcmm` used as the primary
reference for model specification and validation. The package targets large
samples, repeated starts, and multi-model screening workflows where transparent
runtime and classification diagnostics are needed.

New users can start with the quick smoke test below, then move to the detailed
Chinese or English-facing documentation links. R users can also call the Python
engine through the lightweight `reticulate` wrapper in `r/fastlcmm.R`.

This repository is licensed under the Apache License 2.0.

## Scope

The current scope covers single-marker HLME/LCMM models and multivariate common
latent process models. Evaluation is reported in layers: model framework
parity, classification parity, likelihood/BIC agreement, optimization status,
runtime status, and reproducibility.

| Area | FastLCMM entry point | Current status | R lcmm reference |
|---|---:|---|---|
| Gaussian single-marker latent class mixed model | `hlme()` | Implemented and covered by validation scripts | `hlme()` |
| Random intercept and random slope | `hlme()` | Implemented | `hlme(random=...)` |
| Class-membership covariates | `hlme(classmb=...)` | Implemented | `hlme(classmb=...)` |
| Single-marker latent process model | `lcmm()` | Implemented | `lcmm()` |
| Linear link | `lcmm(link="linear")` | Implemented | `link="linear"` |
| Beta link | `lcmm(link="beta")` | Implemented with R-style beta parameterization and stabilized beta CDF integration | `link="beta"` |
| Splines link | `lcmm(link="splines")` | Implemented | `link="5-quant-splines"` |
| Thresholds link | `lcmm(link="thresholds")` | Implemented; run through explicit dedicated validation because integration is slow | `link="thresholds"` |
| EPOCE / Diffepoce | `epoce()`, `Diffepoce()` | Implemented helper API | lcmm post-fit workflow |
| Wald / externVar / VarExpl | `WaldMult()`, `externVar()`, `VarExpl()` | Helper API available; validate separately before making primary claims | lcmm post-fit workflow |
| Multivariate common latent process | `multlcmm()` | Implemented for the validation scope | `multlcmm()` |
| Multivariate nonlinear / ordinal links | `multlcmm(link=[...])` | Linear, beta, and splines are in the regular suite; thresholds is small-scale/smoke by default | `multlcmm(link=...)` |
| Jointlcmm / mpjlcmm | Not exported | Out of current scope | `Jointlcmm()`, `mpjlcmm()` |

## Quick Start

Python 3.11 or 3.12 is recommended. CUDA is optional; all smoke checks below run on CPU.

For details, see [Chinese quick start](docs/zh/01_quickstart.md), [validation protocol](validation/README.md), and [R interface](r/README.md). R users can run `Rscript --vanilla r/smoke_test.R` for a lightweight wrapper check.

```powershell
git clone https://github.com/yueritian/fast_lcmm.git
cd fast_lcmm

python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e .[dev,validation]
# For runtime-only installs, use: python -m pip install -e .[validation]
python tests/smoke_python_api.py
python -m pytest tests -q
```


## Minimal Example

```python
from fast_lcmm import hlme, postprob, simulate_lcmm

df = simulate_lcmm(n_subjects=200, n_timepoints=24, seed=20260613)
fit = hlme(
    df,
    "Y ~ Time + I(Time^2)",
    subject="ID",
    ng=2,
    random="~ 1",
    mixture="~ Time + I(Time^2)",
    rep=20,
    maxiter=10,
    device="cuda",
    verbose=False,
)

classes = postprob(fit)
print(fit.BIC)
print(classes.head())
```

## Validation

FastLCMM includes generated-data validation programs under
`validation/benchmarks`. R `lcmm` is used as a reference implementation for
matched K=2 model structures. Generated class labels are removed before model
fitting and are joined back by subject ID only for evaluation.

When an `ng=1` model is supplied through `B`, the default `multlcmm` start cycle
is:

```text
trajectory_kmeans, residual_quantile, time_slope, link_mean, random_minit
```

Use `rep >= 5` to evaluate one complete cycle. Larger values repeat the cycle
with new seeded random draws where applicable. Without `B`, FastLCMM uses
seeded independent random starts. The result records the effective strategy,
seed, convergence status, class proportions, and per-start log-likelihood.

Main validation entry points:

```powershell
python validation/run_validation.py --suite single --subjects 50 --timepoints 24 --ng 2 --rep 5 --maxiter 50 --r-workers 1 --dtype float64
python validation/run_validation.py --suite multi  --subjects 50 --timepoints 24 --ng 2 --rep 5 --maxiter 50 --r-workers 1 --dtype float64
```

### R `lcmm` Reference

The matched K=2 protocol uses 50 subjects, 24 planned measurements, five
starts, and a 50-iteration budget. All eleven cases produced identical hard
classifications after label alignment (ARI 1.000).

| Model | Fast / R convergence | BIC difference (Fast - R) | Fast time | R time | Interpretation |
|---|---|---:|---:|---:|---|
| `hlme_random_intercept` | 1 / 1 | -0.0002 | 7.56 s | 3.49 s | numerical agreement |
| `hlme_random_slope` | 1 / 1 | -0.0002 | 9.31 s | 4.33 s | numerical agreement |
| `hlme_classmb` | 1 / 1 | -0.0004 | 7.78 s | 5.22 s | numerical agreement |
| `lcmm_linear` | 1 / 1 | 0.0044 | 8.80 s | 1.99 s | numerical agreement |
| `lcmm_beta` | 1 / 1 | -0.0001 | 13.44 s | 8.56 s | numerical agreement |
| `lcmm_splines` | 1 / 1 | 0.0011 | 7.29 s | 4.24 s | numerical agreement |
| `lcmm_thresholds` | 1 / 1 | 0.0135 | 9.45 s | 26.30 s | numerical agreement |
| `mult_linear_linear` | 1 / 1 | -0.0006 | 10.81 s | 108.43 s | numerical agreement |
| `mult_linear_beta` | 1 / 2 | 16.7701 | 36.11 s | 234.14 s | classification agreement; likelihood comparison qualified by optimizer status |
| `mult_linear_splines` | 1 / 1 | 0.0009 | 29.73 s | 174.43 s | numerical agreement |
| `mult_linear_thresholds` | 1 / 2 | not used for parity | 20.37 s | 21.63 s | bounded classification check |

A reference fit with convergence code 2 is not used as a numerical likelihood
target. Classification agreement, likelihood agreement, and convergence status
are reported separately.

### K=2-5 Generated-Truth Validation

Model-consistent generated data cover seven single-marker and four multivariate
families. Separated continuous scenarios recover K=2-5 exactly for the six
non-ordinal single-marker models and the three continuous multivariate models.
The direct ordinal scenario recovers K=2-4 exactly; at K=5 FastLCMM achieves
ARI 0.893 and 95% aligned accuracy, consistent with the observed-data
cross-validation benchmark (ARI 0.877). A shared-latent-process continuous plus
ordinal scenario recovers K=2-5 exactly.

Crossing-trajectory scenarios include random effects, unequal class sizes,
observation noise, and missingness. They characterize classification under
overlap rather than requiring perfect separation.

### ICU-Scale Showcase

The local showcase contains 6,017 subjects and 237,249 longitudinal rows with
four continuous markers. The protocol uses CUDA, `float64`, an `ng=1` minit,
20 repeated starts, a 50-iteration K-class budget, and seed 20260703.

| K | logLik | BIC | convergence | class counts | mean maximum posterior probability | elapsed |
|---:|---:|---:|---:|---|---:|---:|
| 2 | -1,020,843.181 | 2,041,843.003 | 1 | 4,680 / 1,337 | 0.9825 | 127.6 s |
| 3 | -1,004,087.061 | 2,008,365.574 | 1 | 2,275 / 3,222 / 520 | 0.9411 | 223.0 s |
| 4 | -993,857.658 | 1,987,941.577 | 1 | 3,655 / 262 / 964 / 1,136 | 0.9355 | 278.5 s |
| 5 | -987,763.953 | 1,975,788.977 | 1 | 120 / 785 / 449 / 3,424 / 1,239 | 0.9333 | 344.7 s |

Clinical input and subject-level outputs are not distributed with the package.
The tracked showcase directory contains only configuration and executable
benchmark scripts.

### Computational Boundary

Multivariate threshold models require more integration work than continuous-
link models. In a model-consistent generated-data protocol, FastLCMM recovered
K=2-5 exactly, with elapsed times increasing from about 180 seconds at K=2 to
about 1,053 seconds at K=5. A matched R `multlcmm` run with 50 subjects, five
starts, and a 50-iteration budget did not complete within the pre-specified
1,800-second limit. This is a protocol-specific computational boundary, not a
limitation on the model families available in R `lcmm`.

These results support FastLCMM within its implemented Gaussian and continuous
multivariate LCMM scope. They do not imply replacement of the full R `lcmm`
feature set or universal agreement between independently optimized local
maxima.

To collect compact validation tables:

```powershell
python validation/collect_validation_summaries.py validation/reports/benchmarks --out validation/reports/benchmarks/compact_summary.csv
```

## Documentation

English and Chinese documentation are available under `docs/en` and `docs/zh`.

- [English Documentation Index](docs/en/README.md)
- [Chinese Documentation Index](docs/zh/README.md)
- [01 Quick Start](docs/en/01_quickstart.md) / [中文](docs/zh/01_quickstart.md)
- [02 API Reference](docs/en/02_api_reference.md) / [中文](docs/zh/02_api_reference.md)
- [03 Feature Parity](docs/en/03_feature_parity.md) / [中文](docs/zh/03_feature_parity.md)
- [04 Generated Data](docs/en/04_generated_data.md) / [中文](docs/zh/04_generated_data.md)
- [05 Validation Protocol](docs/en/05_validation_protocol.md) / [中文](docs/zh/05_validation_protocol.md)
- [06 Project Structure](docs/en/06_project_structure.md) / [中文](docs/zh/06_project_structure.md)
- [07 R Interface](docs/en/07_r_interface.md) / [中文](docs/zh/07_r_interface.md)
- [08 Parameterization](docs/en/08_parameterization.md) / [中文](docs/zh/08_parameterization.md)

## Citation

Please see [CITATION.cff](CITATION.cff). Formal manuscript citation should be
updated after benchmark reruns and manuscript submission.







