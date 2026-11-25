# 03 Feature Parity and Validation Layers

This page describes the feature scope of FastLCMM relative to the R `lcmm` reference implementation and the layered validation outputs. Validation focuses on model specification, classification, fit statistics, optimization status, and runtime.

## Status Definitions

| Status | Meaning |
|---|---|
| Implemented | The code path exists and has tests or validation entry points |
| Partially implemented | The API or core path exists, but additional R comparison or boundary validation is needed |
| Not implemented | The feature is not available and is outside the documented scope |

## Main Model Scope

| R `lcmm` feature | FastLCMM status | FastLCMM entry point | Validation layer |
|---|---|---|---|
| `hlme` Gaussian single marker | Implemented | `hlme()` | model/classification/likelihood/runtime |
| `hlme` random intercept | Implemented | `random="~ 1"` | model/classification/likelihood/runtime |
| `hlme` random slope | Implemented | `random="~ Time"` | model/classification/likelihood/runtime |
| `hlme` classmb | Implemented | `classmb="~ X1 + X2"` | model/classification/likelihood/runtime |
| `lcmm` linear link | Implemented | `lcmm(link="linear")` | model/classification/likelihood/runtime |
| `lcmm` beta link | Implemented | R-style beta parameterization and stabilized beta CDF integration | model/classification/likelihood/runtime |
| `lcmm` splines link | Implemented | `lcmm(link="splines", intnodes=5)` | model/classification/likelihood/runtime |
| `lcmm` thresholds link | Implemented | ordinal link; computationally heavier | model/classification/likelihood/runtime or bounded validation |
| `multlcmm` continuous Gaussian common latent process | Implemented | multivariate continuous common latent process | model/classification/likelihood/runtime |
| `multlcmm` beta link | Implemented | continuous + beta link | classification parity + likelihood-formula agreement + optimization status |
| `multlcmm` splines link | Implemented | continuous + nonlinear marker link | model/classification/likelihood/runtime |
| `multlcmm` thresholds link | Implemented | continuous + ordinal marker link | bounded/supplementary validation |
| `Jointlcmm` | Not implemented | longitudinal-survival joint model | outside documented scope |
| `mpjlcmm` | Not implemented | joint latent class framework | outside documented scope |

## Post-fit and Statistical Tools

| Feature | FastLCMM status | Notes |
|---|---|---|
| posterior class probability | Implemented | `postprob()` / result `.pprob` |
| class assignment | Implemented | result `.assigned_class` |
| ARI | Implemented | `adjusted_rand_index()` |
| label-aligned classification agreement | Implemented | validation helper |
| BIC / AIC / loglik | Implemented | result attributes |
| trajectory prediction | Implemented | `predict_y()` |
| trajectory plotting | Implemented | `plot_trajectories()` |
| repeated-start loglik plotting | Implemented | `plot_rep_logliks()` |
| EPOCE / Diffepoce | Implemented | helper API; interpret with the relevant validation scope before using as a main claim |
| Wald test | Implemented | helper API; interpret with the relevant validation scope before using as a main claim |
| externVar / VarExpl | Partially implemented | API exists; additional R result checks are needed |

## Validation Fields

Formal result tables use layered fields:

| Field | Meaning |
|---|---|
| `model_parity` | whether FastLCMM and R reference are in the same statistical model family |
| `classification_parity` | R-vs-FastLCMM ARI and label-aligned rate |
| `likelihood_agreement` | loglik/BIC differences and interpretation |
| `optimization_status` | convergence codes, local optima, and start sensitivity |
| `runtime_status` | R time, FastLCMM time, and speedup |

The non-threshold validation and K-selection results support the FastLCMM 1.1 positioning. High-K candidates and nonlinear multivariate beta cases are useful for describing BIC penalty behavior, local optima, and classification stability.

## `mult_linear_beta` Optimization Strategy

`mult_linear_beta` combines a nonlinear beta link, K-class mixture, and common latent process, making it a nonconvex optimization case. The validation runner records the same auditable repeated-start path used by the other supported links:

| Field | Meaning |
|---|---|
| `optimizer_strategy` | actual optimizer strategy, e.g. `staged` |
| `start_strategy` | repeated-start sequence, e.g. `trajectory_kmeans,residual_quantile,time_slope,link_mean,random_minit` |
| `optimization_notes.effective_start_maxiter` | repeated-start iteration budget; equal to the requested `maxiter` |
| `rep_loglik_trace.csv` | loglik, convergence status, class proportions, and selectable status for each start |

When classification agrees and R parameters evaluated under the FastLCMM likelihood are close, but either side has `conv=2` or a nearby local optimum, the result is interpreted through optimization status rather than as a formula-level discrepancy.

## Thresholds Status

`lcmm_thresholds` and `mult_linear_thresholds` are implemented. Threshold links involve ordinal probabilities and integration paths, so they are heavier than linear, beta, and splines links.

- Single-marker `lcmm_thresholds`: formal-scale evidence is available at `n=500, timepoints=24, K=2, rep=50, maxiter=10, r-workers=4`.
- Multivariate `mult_linear_thresholds`: reported through thresholds-special, bounded, or supplementary validation.
- Dedicated long runs should record sample size, `rep`, `maxiter`, `gh_nodes`, `r_thresholds_nmc`, R workers, and timeout.

## `lcmm_thresholds` rep=50 Result

Single-marker `lcmm_thresholds` was validated at `n=500, timepoints=24, K=2, rep=50, maxiter=10, r-workers=4`.

| Metric | FastLCMM | R `lcmm` |
|---|---:|---:|
| loglik | `-13883.182617` | `-13883.141128` |
| BIC | `27828.511315` | `27828.428338` |
| conv | `1` | `1` |
| runtime | `62.03 s` | `780.53 s` |
| speedup | `12.58x` |  |
| R-vs-Fast ARI/aligned | `1.0 / 1.0` |  |
| BIC diff Fast-R | `0.082977` |  |

Layered conclusion: `model_parity=same_model_family`, `classification_parity=classification_parity`, `likelihood_agreement=likelihood_agreement`, `optimization_status=converged`, and `runtime_status=faster_than_R`.

## `mult_linear_thresholds` Validation Scope

`mult_linear_thresholds` is a multivariate common latent process model with a thresholds link. Because R `multlcmm` thresholds reference runs are integration-heavy, this case is reported as bounded/supplementary validation. Additional evidence should start from bounded configurations such as `n=20, rep=5, maxiter=50, r_thresholds_nmc=100` before scaling up.

## Multivariate uncertainty in the development checkout

`fast_lcmm.inference_mult.infer` provides full observed-information covariance and model-based SE for shared random intercepts, K >= 1, M >= 2, with linear, beta and I-spline links. Ordinal and random-slope SE are unsupported. The implementation matrix above is not a claim that every option has independent cross-software validation. See [validation and numerical status](../multivariate_inference.md).
