<p align="center">
  <img src="docs/assets/logo.png" alt="FastLCMM logo" width="520">
</p>

# FastLCMM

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

The public validation system uses generated data with documented generation
parameters. It does not depend on private clinical datasets. R and Python
scripts are stored side by side under `validation/benchmarks`.

Validation output is intentionally more detailed than pass/fail. The main
summary table reports:

- `model_parity`
- `classification_parity`
- `likelihood_agreement`
- `optimization_status`
- `runtime_status`

For nonlinear multivariate beta-link models, classification parity and BIC
agreement are interpreted separately. If R estimates evaluated under the
FastLCMM likelihood agree but independent FastLCMM optimization converges to a
nearby local optimum, the case is reported as classification-level parity with
optimization-level discrepancy.

Machine configuration used for the 1.0 parity runs:

| Component | Configuration |
|---|---|
| CPU | Intel Core i7-7700 |
| Memory | 32 GB |
| Disk | NVMe SSD |
| GPU | MSI GeForce RTX 3060 12 GB |
| R workers | 4 |
| Main protocol | `n=500`, `timepoints=24`, `k=2`, `rep=50`, `maxiter=10` |

Main entry point:

```powershell
python validation/run_validation.py --suite single --subjects 500 --timepoints 24 --ng 2 --rep 50 --maxiter 10 --r-workers 4
python validation/run_validation.py --suite multi  --subjects 500 --timepoints 24 --ng 2 --rep 50 --maxiter 10 --r-workers 4
```

Long R thresholds runs should be executed explicitly:

```powershell
python validation/run_validation.py --suite thresholds-special --thresholds-subjects 100 --timepoints 24 --ng 2 --rep 50 --maxiter 10 --r-workers 4 --allow-long-thresholds-r --timeout-sec 7200
```

Threshold-link models are computationally heavier on both sides. They are not
part of the default long-run core table; use them as small-scale smoke checks or
supplementary validation unless a dedicated long-run plan is recorded.

### Runtime and Classification Evidence

The tables below summarize the 1.0 validation runs against the R `lcmm`
reference. Single-marker cases use `n=500`, `timepoints=24`, `K=2`, `rep=50`,
`maxiter=10`, and `r-workers=4`. Multivariate linear/beta/splines cases use the
same `n=500` main protocol; the multivariate thresholds case is reported as a
bounded thresholds validation run because thresholds integration is substantially
heavier.

Single-marker validation:

| Case | Data and run parameters | FastLCMM time | R `lcmm` time | Speedup | R-vs-Fast classification | BIC diff Fast-R | Conv Fast/R |
|---|---|---:|---:|---:|---|---:|---|
| `hlme_random_intercept` | `n=500`, `t=24`, `K=2`, `rep=50`, `maxiter=10` | 43.17 s | 148.04 s | 3.43x | ARI/aligned = 1.000 / 1.000 | -0.002 | 1 / 1 |
| `hlme_random_slope` | `n=500`, `t=24`, `K=2`, `rep=50`, `maxiter=10` | 109.05 s | 183.37 s | 1.68x | ARI/aligned = 1.000 / 1.000 | -0.002 | 1 / 1 |
| `hlme_classmb` | `n=500`, `t=24`, `K=2`, `rep=50`, `maxiter=10` | 46.64 s | 204.67 s | 4.39x | ARI/aligned = 1.000 / 1.000 | -0.003 | 1 / 1 |
| `lcmm_linear` | `n=500`, `t=24`, `K=2`, `rep=50`, `maxiter=10` | 55.20 s | 83.05 s | 1.50x | ARI/aligned = 1.000 / 1.000 | 0.005 | 1 / 1 |
| `lcmm_beta` | `n=500`, `t=24`, `K=2`, `rep=50`, `maxiter=10` | 132.38 s | 251.84 s | 1.90x | ARI/aligned = 0.992 / 0.998 | 0.329 | 1 / 1 |
| `lcmm_splines` | `n=500`, `t=24`, `K=2`, `rep=50`, `maxiter=10` | 71.85 s | 186.16 s | 2.59x | ARI/aligned = 0.992 / 0.998 | 0.238 | 1 / 1 |
| `lcmm_thresholds` | `n=500`, `t=24`, `K=2`, `rep=50`, `maxiter=10` | 83.83 s | 780.53 s | 9.31x | ARI/aligned = 1.000 / 1.000 | 0.081 | 1 / 1 |

Multivariate validation:

| Case | Data and run parameters | FastLCMM time | R `lcmm` time | Speedup | R-vs-Fast classification | BIC diff Fast-R | Conv Fast/R |
|---|---|---:|---:|---:|---|---:|---|
| `mult_linear_linear` | `n=500`, `t=24`, `K=2`, `rep=50`, `maxiter=10` | 102.31 s | 1349.45 s | 13.19x | ARI/aligned = 1.000 / 1.000 | -0.022 | 1 / 1 |
| `mult_linear_beta` | `n=500`, `t=24`, `K=2`, `rep=50`, `maxiter=10` | 345.84 s | 2986.92 s | 8.64x | ARI/aligned = 1.000 / 1.000 | -2.436 | 1 / 2 |
| `mult_linear_splines` | `n=500`, `t=24`, `K=2`, `rep=50`, `maxiter=10` | 219.95 s | 2360.94 s | 10.73x | ARI/aligned = 1.000 / 1.000 | 0.018 | 1 / 1 |
| `mult_linear_thresholds` | bounded thresholds run: `n=20`, `t=24`, `K=2`, `rep=1`, `maxiter=50` | 59.17 s | 308.27 s | 5.21x | ARI/aligned = 1.000 / 1.000 | -0.899 | 1 / 1 |

For `mult_linear_beta`, the R reference convergence code is reported alongside
classification-level parity and likelihood-formula agreement. For
`mult_linear_thresholds`, the bounded thresholds validation run is reported separately from
the n=500 main protocol because ordinal thresholds integration is the heaviest
validation path.

### Current Validation Snapshot

As of the 2026-06-28 validation snapshot, the regular non-threshold K=2 suite
supports the main FastLCMM parity claims. A K-selection run over `K=1,2,3,4`
selected `K=2` for both FastLCMM and R `lcmm` in `hlme_random_intercept`,
`lcmm_beta`, `mult_linear_linear`, and `mult_linear_beta`.

For `mult_linear_beta`, report classification parity and likelihood-formula
agreement separately from optimizer status. When the R reference fit has
`conv=2`, the correct label is R convergence review, not a formula-level
failure.

Threshold-link models are computationally heavy on both sides, and R is usually
slower. They remain implemented, but are treated as small/medium dedicated or
supplementary validation unless a dedicated long-run plan is recorded.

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

## Citation

Please see [CITATION.cff](CITATION.cff). Formal manuscript citation should be
updated after benchmark reruns and manuscript submission.







