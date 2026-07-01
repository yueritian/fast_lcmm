# R Interface

FastLCMM is implemented in Python. This directory provides a lightweight R bridge through `reticulate` for users who prefer to start from R scripts.

This is not a CRAN-style R package. It is a sourceable wrapper around the Python API.

## Setup

Install FastLCMM in the Python environment that `reticulate` will use:

```bash
python -m pip install -e .[validation]
```

Install `reticulate` in R:

```r
install.packages("reticulate")
```

## Smoke Test

Run the source/syntax check from the repository root:

```bash
Rscript --vanilla r/smoke_test.R
```

If `reticulate` is installed and the selected Python environment can import
`fast_lcmm`, the script also runs a tiny end-to-end `hlme()` fit. When testing
from a source checkout before installation, set `PYTHONPATH` to the local `src`
directory. To force a specific Python interpreter:

```bash
FASTLCMM_PYTHON=/path/to/python PYTHONPATH=/path/to/fast_lcmm/src Rscript --vanilla r/smoke_test.R
```

## Minimal Example

```r
source("r/fastlcmm.R")

# Optional: choose a specific Python before importing fast_lcmm.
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

## Scope

The R wrapper exposes the main Python entry points:

- `fastlcmm_hlme()`
- `fastlcmm_lcmm()`
- `fastlcmm_multlcmm()`
- `fastlcmm_postprob()`
- `fastlcmm_bic()`
- `fastlcmm_loglik()`

R `lcmm` remains the reference implementation for validation scripts under `validation/benchmarks`. The wrapper here is for convenient use of the FastLCMM Python engine from R.


## Validation Status

The wrapper is syntax/source checked with R. Full end-to-end execution requires
an R environment with `reticulate` installed and a Python environment where
`fast_lcmm` is importable.
