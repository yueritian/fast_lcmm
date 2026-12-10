# Supported features

## Models

| Capability | FastLCMM |
|---|---|
| Gaussian single-outcome models | `hlme()`; random intercept/slope, class-membership covariates, BM/AR residual correlation |
| Single-outcome latent process | `lcmm()`; linear, beta, I-spline and threshold links |
| Multiple markers sharing a latent process | `multlcmm()`; marker-specific links |
| Trajectory fixed effects | Intercept and contiguous raw powers of one time variable, degree 1–5; no additional fixed covariates |
| Class-specific effects | All fixed time terms; partial mixtures are unsupported |
| Multi-start search | `rep`, reproducible seeds, start strategies and per-start diagnostics |
| Alternative local solutions | Retention and inspection through the model-search interfaces |
| Execution | CPU or a single CUDA device |
| Longitudinal-survival joint models | Not implemented |
| Multivariate class-membership covariates | Not implemented |

Formulas and option combinations are described in the [API reference](02_api_reference.md).

## Results and inference

| Output | Interface |
|---|---|
| Log-likelihood, AIC, BIC | Result attributes and `summarytable()` |
| Posterior class probabilities | `.pprob`, `postprob()` |
| Predictions and trajectories | `predict_y()`, `plot_trajectories()` |
| Search diagnostics | Per-start records, `plot_rep_logliks()` |
| Continuous multivariate covariance, SE and intervals | `inference_mult.infer()` for shared random intercepts; linear, beta and I-spline links |
| Single-outcome SE and Wald contrasts | Hessian path for complete converged fitted states |

Multivariate inference checks observed information and reports numerical
status. Ordinal and random-slope multivariate SE are unsupported. See the
[inference guide](../multivariate_inference.md) for numerical conditions.

Predictions are fixed-effect locations on the original outcome scale;
nonlinear inverse links are not integrated marginal means. Prediction
intervals and ordinal category probabilities are unsupported. EPOCE uses
complete saved Gaussian states; `externVar` and `VarExpl` have partial support.

## Validation records

The [paper protocols](../../replication/README.md) cover continuous numerical
references, known-class recovery, nonlinear models and performance. Additional
threshold-link studies have their own integration settings and budgets under
[validation](../../validation/README.md).

| Field | Meaning |
|---|---|
| `model_parity` | Statistical model agreement |
| `classification_parity` | ARI and label-aligned agreement |
| `likelihood_agreement` | Log-likelihood and BIC differences |
| `optimization_status` | Convergence, local solutions and start sensitivity |
| `runtime_status` | Recorded times and their comparison |

Each experiment keeps its model settings and source identifiers. Capabilities
and validation records are listed separately so an implemented option can be
distinguished from a tested protocol.
