# 02 API Reference

The current development checkout adds `fast_lcmm.inference_mult.infer` for continuous multivariate shared-random-intercept models. It returns full covariance, SE, transformed intervals and warnings without refitting. See the [inference API and scope](../multivariate_inference.md). The dated baseline notes below describe the unchanged fitting APIs.

> **1.1.1.dev1 paper baseline (2026-11-23).** See the [release record](../../RELEASE.md) for validated profiles. Single-outcome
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
> See the [release notes](../../RELEASE.md).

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
| `n_finalists` | maximum final refinements, default 3; an already converged non-beta fit with K<=2 needs only one |
| `search_branches` | default 1; explicitly setting 2 retains one verified, posterior-distinct local solution for subsequent continuous shared-random-intercept expansion searches, within the total `rep` optimizer-call budget |
| `min_class_prop` | selection guard on posterior-mean class proportions, default 0.01; zero disables the guard without changing convergence tolerances |
| `gh_nodes` | Integration budget for ordinal models; supported continuous Gaussian latent-process paths integrate random effects analytically |

Start-strategy conventions:

- with an `ng=1` model in `B`, the default cycle is
  `trajectory_kmeans,residual_quantile,time_slope,link_mean,random_minit`;
- default mode without `B`: seeded independent random starts;
- `rep >= 5` evaluates one complete default cycle;
- when the one-class initialization contains a beta link, the default cycle becomes `marker_trajectory_kmeans,lcmm_gridsearch_like_wide,trajectory_kmeans,residual_quantile,random_minit`; explicitly requested strategies are preserved;
- with the same data and model structure, expanding an existing multi-class `B` duplicates a component and divides its prior weight; density is preserved when shared parameters are restored exactly and numerical protection is inactive, and subsequent starts perturb the parameters;
- `lcmm_gridsearch_like` uses an R-like parameter layout; positive-domain rejection need not match R's proposal distribution or random stream.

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
- Float64 continuous random-intercept fits can receive bounded precision refinement (at most 64 identified coordinates). Multivariate optimization scales its objective by analysis-unit count, but convergence still checks the total score against `1e-4`. Newton steps require positive observed information; failed refinement does not certify convergence. Beta probabilities use a differentiable continued fraction and complementary tails, avoiding fixed-quadrature errors at extreme shapes. The Jacobian uses the analytic log density instead of flooring tiny densities at `1e-12`. Beta shapes and scale retain their actual positive values; unrepresentable values fail explicitly. See [NIST DLMF 8.17](https://dlmf.nist.gov/8.17#v).
- Multiple final candidates receive refinement; selection, class support, and convergence follow the shared diagnostic rules below.
- `multlcmm_likelihood_diagnostic()` evaluates fixed parameters without optimization. It defaults to `float64`, accepts an explicit `dtype`, and reports its actual precision so single-precision rounding is not mistaken for likelihood disagreement.
- The retained N=50 `linear+beta` R reference has `conv=2` and is not counted as a converged endpoint comparison. The current FastLCMM nonlinear profile completes its 12 declared protocols; post-fit inference additionally agrees with independent differentiation of the actual lcmm likelihood at fixed parameter points. Saved-R covariance and same-point curvature comparisons are reported separately in the inference evidence.

## Result selection and failure diagnostics (development change, 2026-10-08)

All four fitting entry points expose `selection_policy="converged"`, `class_support_policy="warn"`, and `min_class_prop=0.01`. The default prefers the highest-likelihood verified converged candidate. If none converges, a numerically valid fallback is returned with `conv=2` and a warning. Explicit `selection_policy="highest_loglik"` permits a higher-likelihood unfinished candidate without hiding its convergence status.

Small posterior-mean classes are diagnostic warnings by default. Explicit `class_support_policy="filter"` restricts selection; when no candidate satisfies it, the fallback reports the constraint as unsatisfied. The threshold must satisfy `0 <= min_class_prop < 1/ng` and is independent of convergence tolerances. This changes the historical support-first likelihood selection. Record policy changes in benchmark comparisons; do not reinterpret changed acceptance rules as improved optimization. Explicit highest-loglik plus filter requests a similar ordering to the old engine, but actual returned-state checks still apply.

Results expose `fit_status`, `numerically_converged`, `fit_warnings`, and `fit_diagnostics`; candidate diagnostics remain in `rep_diagnostics`. A higher-likelihood unfinished candidate produces `unconverged_loglik_gap` and a search warning. Convergence does not certify global optimality, statistical identifiability, or the number of classes; `global_optimum_certified` is always false. `FitWarning` uses normal Python warnings even with `verbose=False`. `FitError.candidate_diagnostics` retains failed-start reasons when no valid fit can be returned. Single-marker bootstrap is skipped for an unconverged fit. `summarytable()` retains failed rows but recommends BIC only among converged fits satisfying explicitly requested constraints.

Finite likelihood, finite model state, and finite normalized posterior probabilities define candidate validity. Total multivariate likelihood is no longer rejected by a fixed magnitude cap: observation count and measurement units affect its magnitude. State retention is bounded in convergence/support groups, while diagnostic rows are preserved. Refinement budgets remain explicit in `optimization_notes`; `maxiter` is not an overall budget for all starts and refinements.

When `multlcmm` receives a fitted mixture `B` with `1 < B.ng < ng`, it duplicates a component and divides that component's prior weight among the copies. Before jitter this preserves the inherited density when shared parameters are restored exactly and numerical prior protection is inactive. Existing prior floors and random-slope covariance protection can perturb this equality near their boundaries. Later starts cycle through source components ordered by decreasing prior, rather than splitting only the largest component. The actual parent, rank and prior-floor status are recorded in each start's diagnostics. This uses the requested number of starts; it does not automatically fit lower-class models or certify a global optimum.

For default continuous-marker expansion starts, the first start remains an unperturbed anchor. Later starts separate copied class effects along posterior-weighted subject trajectory coefficient directions, cycling through axes and amplitudes within the requested `rep`. Geometry is prepared once per fit, using only observed outcomes and the inherited model's posterior probabilities. Explicit `start_strategies` keep their requested initialization. After the finite direction bank is exhausted, or when geometry is unsupported, guarded or over budget, existing random jitter is used. Geometry is skipped for `rep=1`; pre-allocation proxies limit extra storage to 256 MiB and work to 50 million units, with chunked row statistics. These are conservative proxies; runtime peak memory still needs measurement. Each start reports its actual direction, amplitude, resource estimate and fallback reason.

Identical effective class coefficients give identical component densities, so their prior weights are not separately identifiable. A small score cannot certify such a mixture. Unperturbed expansion starts require a positive-information certificate after refinement even if optimization introduces tiny rounding differences between the copies.

Optional `search_branches=2` keeps the inherited duplicated density as an unoptimized, uncertified fallback. With a valid retained alternative, `ceil(rep/2)` optimizer calls use the primary branch and `floor(rep/2)` use the alternative; otherwise the original separated starts are preserved and the freed call explores parameter jitter. Refinement remains bounded by `n_finalists`, reserving one slot for another available branch. Each result stores at most one converged, positive-information-certified alternative whose posterior probabilities remain distinct after aligning class labels. The probability tolerance of 0.001 is a diversity heuristic, not a convergence tolerance. Set this option explicitly at each subsequent K; saved and reloaded results preserve the alternative. Reuse requires matching model configuration and active inputs, including precision; rejected reuse is reported. A 64 MiB posterior-workspace proxy bounds retention, and active-input hashing uses row blocks. Inspect `optimization_notes['mode_search']` for actual branches, optimizer calls, refinements and fallback reasons. This option does not guarantee a global optimum, and its additional evaluation and state-retention costs belong in timing comparisons.

Beta shapes use stable log-sigmoid coordinates and beta scale uses its actual exponential, without artificial shape/scale floors or ceilings. Imported positive beta4 values retain their magnitude. Rescaled observations must lie strictly inside (0,1). Unrepresentable coordinates, a failed continued fraction, or invalid probabilities produce explicit numerical errors rather than clipped convergence. With `epsY=0`, observations at range boundaries fail; select an appropriate positive `epsY` explicitly. Boundary limits and weak identifiability can still make optimization difficult; removing clamps does not establish an identifiable finite maximum for every beta model.

Float64 continuous beta random-intercept refinement uses the link value at the training observation median as an optimizer location coordinate, with local curvature scaling. A detached coordinate offset makes the origin map exactly to stored canonical parameters, so score and information certification refer to the same actual state. This invertible transform preserves the likelihood, stored parameter format, and model constraints. Its additional budget per finalist is at most 64 identified coordinates, two LBFGS rounds of at most 50 iterations each, and 12 Newton iterations with at most 16 backtracking trials per step. When a beta location is limited by floating-point resolution, refinement may attempt four rounds of canonical score correction, each evaluating at most three nuisance-coordinate proposals, plus at most three joint score steps with four backtracking candidates per step. Each joint candidate may use the same bounded location correction. Near-stationary interior points receive this correction before another Newton step; an unsuccessful refinement may use it as a fallback. Candidates must improve the actual full score and preserve the original likelihood within rounding; fixed and identification coordinates remain unchanged. SVD truncation supplies search directions only. This budget is separate from each start's `maxiter`. Candidate diagnostics record objective evaluations, stage traces, and failures. Certification still requires a total score at most `1e-4` in the original parameters, positive local information under the unchanged threshold, predicted remaining likelihood gain at most `tol`, and no active numerical guard. Score correction alone does not confer certification. An improved but uncertified fit remains unconverged.

`precision_objective_evaluations` counts optimizer-coordinate objective calls, as stated by `precision_objective_evaluation_scope`; it is not the total number of model calls. Additional correction attempts, accepted iterations, and model evaluations are recorded separately by `precision_rounding_score_*`. Returned iteration counts include attempted correction rounds, while LBFGS iterations and stage counts remain separately available. Conditional location ULP diagnostics hold nuisance parameters fixed; successful joint adjustments can reduce score even when that conditional resolution estimate is large.

`precision_joint_score_*` records canonical joint-search work, with its evaluation scope, screening and embedded location correction counted separately. Returned iteration counts include attempted joint steps and all attempted embedded location rounds. `precision_final_information` records the information/gain recheck after an early score correction; when absent, the ordinary Newton trace records certification information.

Refinement and initialization covariance estimation bound a curvature-work proxy: scalar observations times squared free-coordinate count must not exceed 20,000,000. Above this limit they record `skipped_curvature_work_limit` or a diagonal initialization approximation. This proxy is not a runtime or memory guarantee. Skipping refinement does not change an existing convergence assessment. Each finalist retains its refinement or skip diagnostics, even when it is not selected. `fit_diagnostics["precision_certified"]` separately indicates successful curvature refinement of the selected state; `conv=1` alone does not imply that certification. Beta diagnostics distinguish actual LBFGS iterations, stage count, and objective evaluations. Unrepresentable initializations fail individually while other starts continue; `FitError` retains diagnostics if all fail.

Internal parameter-table import helpers require an explicit `fixed_formula`. Fast tables must include all coefficients and nuisance parameters: dimensions and outcomes follow that formula, and missing, duplicate, non-finite or unknown entries fail explicitly. Both actual time-column coefficient labels and legacy `Time` labels are accepted as complete layouts. The R importer remains restricted to two classes, two markers (`linear+beta`), a quadratic time model and random intercept; unsupported layouts fail explicitly. These helpers are used for parameter audits and are not used to select fitted solutions.

Beta link evaluation retains the actual smaller probability tail for centering. The continued-fraction convergence criterion alone does not ensure this tail is small. When the smaller complement would require a slowly converging opposite fraction, a bounded small-shape logarithmic series is used on `a<=0.1`, `a/b<=1`, `z<=0.5`, `b*z<=1`. Its log-gamma difference is evaluated by a smooth digamma-difference integral with 16 Gauss–Legendre nodes; the probability uses `log1p` and `expm1`, with at most 128 series terms. A geometric stopping envelope preserves shape derivatives at integer shapes. These are numerical representations of the same incomplete-beta function, following [DLMF 8.17.7](https://dlmf.nist.gov/8.17#ii), with no change to model parameters or score tolerances. The optimizer coordinate transform is equivalent in real arithmetic; canonical floating-point location storage may still limit attainable scores at tiny scales, and such fits are not automatically certified as converged.

Optimizer checkpoint replay requires the original driver digest and event-bound digests for both initial and finished checkpoint files. Missing historical digests or a digest mismatch reject replay; old files are preserved. A replayed checkpoint receives its own completion digest, so subsequent replay checks the new file rather than assuming it matches the previous serialization.

For staged multivariate fits, Adam warmup retains its best evaluated full-likelihood state, including the entry and final states. The joint LBFGS stage cannot replace a better initial, fixed-link or warmup checkpoint with a worse state. Diagnostics expose the terminal and retained likelihoods and any restoration. A restored earlier-stage checkpoint is evaluated with the full parameter score and remains unconverged until subsequent joint refinement certifies it. Optimization step budgets and random streams are unchanged; parameter snapshots and boundary evaluations add a small resource cost.

Beta precision refinement can use a damped Newton direction when the scaled information is weak or indefinite. The shift affects the search metric only: unmodified information, the original full score and likelihood still determine certification. Its budget remains at most 12 curvature steps and 16 backtracking trials per step. Gains within the existing likelihood rounding tolerance are treated as ties and ranked by the actual canonical score, preventing arithmetic noise from replacing a better stationary state. Failed refinement records conditional location resolution from the actual floating-point ULP and one-coordinate curvature; this diagnosis holds nuisance parameters fixed and does not prove absence of a finite maximum or inability of other parameters to adjust.

Scalar beta shapes share shape-only normalization and small-shape quadrature within a call while observation calculations remain vectorized. No cross-call parameter values or derivatives are cached, and independently estimated equal-valued shapes retain separate derivative paths. These are workload reductions for the same likelihood; kernel timings do not by themselves establish whole-fit acceleration.

`multlcmm(beta_start_jitter="canonical")` preserves the existing default perturbations. Explicit `beta_start_jitter="median"` perturbs beta location in the training-median link coordinate and recentres it after shape or scale changes; beta mixtures require `B`. This is an experimental initialization option: equal-budget checks did not show consistent benefit and could find only a nearly empty class, so it is not the default. Non-beta perturbation scales are unchanged, and `rep_diagnostics` identifies the coordinates used. Equivalent median-coordinate final refinement and this optional initialization scheme are separate steps.

A one-class fit from `multlcmm(..., ng=1)` can be supplied explicitly as `B` to a mixture fit. Count this extra fit in total workflow time; it is not added automatically and need not help every model. Full-vector initialization rejects complete proposals violating positive parameter domains, with at most 32 draws. Exhaustion retains the initial mean and records `start_draw_fallback_to_mean`, without imposing a beta-scale floor. Initialization covariance differences use relative steps for positive coordinates; invalid trials produce a documented diagonal fallback. This covariance is an initialization proposal, not a final-model standard-error estimator.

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
