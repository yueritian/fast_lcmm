# R Interface

> This optional wrapper accompanies `v1.1.1.dev1`. The default Python/CPU reproduction does not require R; matched R reference experiments are separate protocols.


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

`fastlcmm_multlcmm()` explicitly forwards the reproducibility controls added to
the Python engine: `B`, `start_strategies`, `optimizer_strategy`, `gh_nodes`,
`device`, `dtype`, and `seed`. When `B` is omitted, the Python default uses
seeded independent starts. With an `ng=1` model in `B`, the default cycles
through `trajectory_kmeans`, `residual_quantile`, `time_slope`, `link_mean`,
and `random_minit`; use `rep >= 5` to evaluate one complete cycle.

The single-marker `fastlcmm_hlme()` and `fastlcmm_lcmm()` wrappers also expose
`seed`; their repeated starts consume one seeded CPU random stream.


## Validation Status

The wrapper is syntax/source checked with R. Full end-to-end execution requires
an R environment with `reticulate` installed and a Python environment where
`fast_lcmm` is importable.
