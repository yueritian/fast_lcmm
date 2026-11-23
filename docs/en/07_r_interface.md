# 07 R Interface

FastLCMM is implemented as a Python package. The repository includes a lightweight R wrapper based on `reticulate` for R users:

```text
r/fastlcmm.R
```

This is not a CRAN-style R package. It is a sourceable bridge that calls the Python `fast_lcmm` API without changing the core model implementation.

## Setup

Install FastLCMM in the Python environment:

```powershell
python -m pip install -e .[validation]
```

Install `reticulate` in R:

```r
install.packages("reticulate")
```

## Smoke Test

From the repository root:

```powershell
Rscript --vanilla r/smoke_test.R
```

The script always checks whether `r/fastlcmm.R` can be sourced. If `reticulate` is installed and the selected Python environment can import `fast_lcmm`, it also runs a tiny end-to-end `hlme()` fit.

To force a specific Python interpreter, set environment variables. When testing from the source tree, also point `PYTHONPATH` to `src`:

```powershell
$env:FASTLCMM_PYTHON="C:\path\to\python.exe"
$env:PYTHONPATH="C:\path\to\fast_lcmm\src"
Rscript --vanilla r/smoke_test.R
```

## Minimal Example

```r
source("r/fastlcmm.R")

# Optional: choose the Python executable used by reticulate.
# fastlcmm_configure(python = "/path/to/python")

df <- fastlcmm_simulate_lcmm(n_subjects = 100, n_timepoints = 12, seed = 20260613)

fit <- fastlcmm_hlme(
  df,
  fixed = "Y ~ Time + I(Time^2)",
  subject = "ID",
  ng = 2,
  random = "~ 1",
  mixture = "~ Time + I(Time^2)",
  rep = 5,
  maxiter = 5,
  device = "cpu"
)

fastlcmm_bic(fit)
head(fastlcmm_postprob(fit))
```

## Current Scope

The R wrapper exposes:

| R wrapper | Python API |
|---|---|
| `fastlcmm_hlme()` | `fast_lcmm.hlme()` |
| `fastlcmm_lcmm()` | `fast_lcmm.lcmm()` |
| `fastlcmm_multlcmm()` | `fast_lcmm.multlcmm()` |
| `fastlcmm_postprob()` | `fast_lcmm.postprob()` |
| `fastlcmm_bic()` | result `.BIC` |
| `fastlcmm_loglik()` | result `.loglik` |

R `lcmm` remains the reference implementation in validation scripts. The wrapper is for convenient access to the FastLCMM Python engine from R.

## Test Status

The wrapper is checked by `r/smoke_test.R`. With `reticulate` installed and Python configured through `FASTLCMM_PYTHON` / `PYTHONPATH` when needed, the smoke test can import `fast_lcmm`, read the version, run a small `hlme()` fit, and retrieve BIC and posterior rows from R.

`fastlcmm_multlcmm()` forwards `B`, `start_strategies`,
`optimizer_strategy`, `gh_nodes`, `device`, `dtype`, and `seed`. Without `B`,
the Python engine uses seeded independent starts; with an `ng=1` model in `B`,
the default repeated-start cycle is `trajectory_kmeans`, `residual_quantile`,
`time_slope`, `link_mean`, and `random_minit`. The smoke test also checks
`dtype` and `seed` propagation through this wrapper.

`fastlcmm_hlme()` and `fastlcmm_lcmm()` likewise forward `seed` to the shared
CPU repeated-start stream.
