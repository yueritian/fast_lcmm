# 02 API Reference

This page describes the current public APIs, key arguments, and intended use cases.

## `hlme`

Gaussian single-marker latent class mixed model.

```python
from fast_lcmm import hlme

fit = hlme(
    data,
    "Y ~ Time + I(Time^2)",
    subject="ID",
    ng=2,
    random="~ 1",
    mixture="~ Time + I(Time^2)",
    classmb=None,
    nwg=True,
    idiag=False,
    rep=50,
    maxiter=10,
    device="cuda",
    verbose=False,
)
```

| Argument | Meaning |
|---|---|
| `data` | pandas DataFrame in long format |
| `fixed` | fixed-effect formula, e.g. `"Y ~ Time + I(Time^2)"` |
| `subject` | subject ID column |
| `ng` | number of latent classes; commonly compared over `1,2,3,4` |
| `random` | random-effect formula; random intercept and random slope are supported |
| `mixture` | class-specific time trajectory terms |
| `classmb` | class-membership covariates, e.g. `"~ X1 + X2"` |
| `nwg` | whether to allow class-specific residual scale |
| `idiag` | whether to use diagonal random-effect covariance |
| `rep` | number of repeated starts |
| `maxiter` | maximum iterations per start |
| `device` | `"cuda"` or `"cpu"` |

## `lcmm`

Single-marker latent process model with outcome links.

```python
from fast_lcmm import lcmm

fit = lcmm(
    data,
    "Y ~ Time + I(Time^2)",
    subject="ID",
    ng=2,
    random="~ 1",
    mixture="~ Time + I(Time^2)",
    link="linear",
    rep=50,
    maxiter=10,
    device="cuda",
    verbose=False,
)
```

| link | Description | R reference |
|---|---|---|
| `linear` | continuous marker with linear link | `link="linear"` |
| `beta` | marker on the 0-1 interval | `link="beta"` |
| `splines` | nonlinear continuous link | `link="5-quant-splines"` |
| `thresholds` | ordinal marker | `link="thresholds"` |

Python uses explicit arguments where possible; R reference scripts handle mapping to R `lcmm` link syntax.

## `multlcmm`

Multivariate common latent process model. The 1.0 code supports marker-specific outcome links.

```python
from fast_lcmm import multlcmm

fit = multlcmm(
    data,
    "Y_cont1 + Y_ord ~ Time + I(Time^2)",
    subject="ID",
    ng=2,
    random="~ 1",
    link=["linear", "thresholds"],
    n_categories={"Y_ord": 4},
    rep=50,
    maxiter=10,
    gh_nodes=10,
    device="cuda",
    verbose=False,
)
```

| link | Description |
|---|---|
| `linear` | continuous Gaussian marker |
| `beta` | marker on the 0-1 interval |
| `splines` | nonlinear continuous marker |
| `thresholds` | ordinal marker |

Supported scope:

- multiple markers sharing one latent process;
- outcome-specific intercepts;
- outcome-specific loadings;
- outcome-specific residual standard deviations;
- multivariate `linear`, `beta`, `splines`, and `thresholds` links;
- random intercept under nonlinear or ordinal multivariate links.

Notes:

- `linear+thresholds` is computationally heavier and is run through the `thresholds-special` bounded validation suite with timeout control.
- Random slope is not currently supported for multivariate nonlinear or ordinal links; passing `random="~ Time"` raises an error.

## Post-fit API

| Function | Use |
|---|---|
| `summarytable()` | summary table for multiple models |
| `postprob()` | posterior class probabilities |
| `plot_trajectories()` | trajectory plots |
| `plot_rep_logliks()` | repeated-start log-likelihood plots |
| `adjusted_rand_index()` | ARI classification agreement |
| `hessian_se()` | Hessian-based standard errors |
| `ci_beta()` | confidence intervals for fixed effects |
| `wald_test()` | Wald test |
| `predict_y()` | trajectory prediction |
| `epoce()` | out-of-sample score |
| `Diffepoce()` | comparison between two EPOCE results |
| `WaldMult()` | multi-parameter Wald test entry point |
| `externVar()` | external-variable analysis entry point |
| `VarExpl()` | explained-variance entry point |

## R Wrapper Usage

The R wrapper receives R data frames and formulas, converts them through `reticulate`, calls Python `fast_lcmm`, and returns R-friendly summaries, posterior probabilities, and plots.

```r
library(reticulate)
fl <- import("fast_lcmm")

fit <- fl$hlme(
  data,
  "Y ~ Time + I(Time^2)",
  subject = "ID",
  ng = 2L,
  random = "~ 1",
  mixture = "~ Time + I(Time^2)",
  rep = 50L,
  maxiter = 10L,
  device = "cuda",
  verbose = FALSE
)
```
