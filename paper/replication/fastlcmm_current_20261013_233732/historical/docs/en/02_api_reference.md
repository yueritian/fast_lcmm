# 02 API Reference

> **1.1.1.dev0 (2026-10-05): execution validation in progress.** Single-outcome
> `hlme` and `lcmm` accept `dtype="auto"` (float64), `"float64"` or `"float32"`.
> Bootstrap preserves the fitted precision. Fixed formulas
> support an intercept and contiguous raw powers of one time variable, up to
> degree five (`Time + I(Time^2)` or `poly(Time, 2, raw=TRUE)`). `mixture=None`
> makes all fixed time effects class-specific. Partial mixtures, additional
> fixed covariates and orthogonal polynomial formulas raise errors.
>
> LCMM estimates default class priors, fixes its first latent intercept and
> residual scale, and rejects residual correlation and ordinal random slopes.
> Gaussian HLME retains BM/AR and returns original-scale loglik/AIC/BIC.
> `predict_y` returns original-scale fixed-effect locations; nonlinear inverse
> links are not integrated marginal means. New subjects use fitted priors
> (classmb covariates required where applicable). Multivariate output has an
> `outcome` column; `outcome=...` selects a marker. Prediction intervals and
> ordinal category probabilities are unsupported.
>
> Hessian SE requires a complete converged single-outcome state and valid
> observed information; it caches covariance for Wald contrasts. EPOCE supports
> complete saved Gaussian states only and is a marginal score. Incomplete legacy
> states are rejected. Spline bootstrap/B initialization is unsupported.
> Bootstrap needs at least max(10, requested//5) converged repetitions.
> See the [fix report](../reviews/fix_report_20261005.md).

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
    seed=13,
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
| `seed` | base seed for the shared CPU `float64` repeated-start stream |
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
    seed=13,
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

Multivariate common latent process model with marker-specific outcome links.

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

Advanced reproducibility and validation controls:

| Argument | Meaning |
|---|---|
| `device` | `"cuda"` or `"cpu"`; CUDA is the primary acceleration target |
| `dtype` | `"auto"`, `"float32"`, or `"float64"`; use explicit `float64` when numerical comparability is required |
| `seed` | base seed for the CPU random-start stream |
| `B` | optional one-class or previous fit used as a minit/start model |
| `start_strategies` | repeated-start scheme; with `B`, `None` uses the diversified default cycle; without `B`, it uses seeded independent random starts |
| `optimizer_strategy` | optimizer schedule, default `"staged"` |
| `gh_nodes` | Integration budget for ordinal models; supported continuous Gaussian latent-process paths integrate random effects analytically |

Start-strategy conventions:

- with an `ng=1` model in `B`, the default cycle is
  `trajectory_kmeans,residual_quantile,time_slope,link_mean,random_minit`;
- default mode without `B`: seeded independent random starts;
- `rep >= 5` evaluates one complete default cycle;
- `lcmm_gridsearch_like` is available as an explicit R-compatible start-vector sampler.

Supported scope:

- multiple markers sharing one latent process;
- marker-specific link functions on a shared latent-process scale;
- outcome-specific residual standard deviations;
- multivariate `linear`, `beta`, `splines`, and `thresholds` links;
- random intercept under nonlinear or ordinal multivariate links.

Notes:

- Explicit minit-dependent `start_strategies` require `B`; FastLCMM raises an error instead of silently ignoring the requested strategy.
- See [Parameterization and Constrained Optimization](08_parameterization.md) for the model scale, positivity/monotonicity transformations, and R-like start-vector mapping.
- `linear+thresholds` is computationally heavier and is run through the `thresholds-special` bounded validation suite with timeout control.
- Random slope is not currently supported for multivariate nonlinear or ordinal links; passing `random="~ Time"` raises an error.
- Float64, multi-marker, linear-link random-intercept fits can receive a bounded
  end-stage precision polish (at most 64 identified coordinates). The optimizer
  scales the objective by subject count, but convergence still checks the total
  score against `1e-4`. Newton steps require positive observed information;
  active scale guards or failed steps do not certify convergence. The trace is
  stored in `rep_diagnostics`. This step is not a standard-error estimate.
- Current numerical parity for multivariate `linear+beta` remains unresolved:
  the cached R endpoint is not converged and optimization endpoints differ.
  Do not treat matching classifications as proof of likelihood equivalence.
  This limitation is distinct from the validated single-marker beta case.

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
