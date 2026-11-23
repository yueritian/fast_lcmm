# 05 Validation Protocol

The validation protocol is designed to make R `lcmm` vs FastLCMM comparisons reproducible for developers, reviewers, and users. It separates model structure, classification, BIC/loglik, optimization status, and runtime.

## Unified Entry Point

```powershell
python validation/run_validation.py --help
```

Key arguments:

| Argument | Meaning |
|---|---|
| `--suite` | `single`, `multi`, `scale`, `difficulty`, `k-selection`, `thresholds-special` |
| `--subjects` | number of subjects, e.g. `500` or `500,1000,2000` |
| `--timepoints` | number of timepoints; main setting is `24` |
| `--ng` | number of latent classes K |
| `--rep` | repeated starts |
| `--maxiter` | maximum iterations per start |
| `--r-workers` | R gridsearch workers |
| `--gh-nodes` | FastLCMM Gauss-Hermite or QMC integration nodes |
| `--r-thresholds-nmc` | Monte Carlo integration points for R `multlcmm(link="thresholds")` |
| `--allow-long-thresholds-r` | explicitly allow long R thresholds runs |
| `--timeout-sec` | timeout per R or Python subprocess |

## Test Machine

| Component | Configuration |
|---|---|
| CPU | Intel Core i7-7700 |
| Memory | 32 GB |
| Disk | NVMe SSD |
| GPU | MSI GeForce RTX 3060 12 GB |
| R workers | 4 |

## Default Single-Marker Methods

```powershell
python validation/run_validation.py --suite single --subjects 500 --timepoints 24 --ng 2 --rep 50 --maxiter 10 --r-workers 4
```

This command runs 6 non-threshold methods:

| method | R model | FastLCMM model |
|---|---|---|
| `hlme_random_intercept` | `hlme(random=~1)` | `hlme(random="~ 1")` |
| `hlme_random_slope` | `hlme(random=~Time)` | `hlme(random="~ Time")` |
| `hlme_classmb` | `hlme(classmb=~X1+X2)` | `hlme(classmb="~ X1 + X2")` |
| `lcmm_linear` | `lcmm(link="linear")` | `lcmm(link="linear")` |
| `lcmm_beta` | `lcmm(link="beta")` | `lcmm(link="beta")` |
| `lcmm_splines` | `lcmm(link="5-quant-splines")` | `lcmm(link="splines")` |

Single-marker thresholds can be launched explicitly:

```powershell
python validation/run_validation.py --suite single --single-methods lcmm_thresholds --subjects 500 --timepoints 24 --ng 2 --rep 50 --maxiter 10 --r-workers 4 --timeout-sec 7200
```

## Default Multivariate Methods

```powershell
python validation/run_validation.py --suite multi --subjects 500 --timepoints 24 --ng 2 --rep 50 --maxiter 10 --r-workers 4
```

This command runs 3 non-threshold methods plus the dedicated thresholds case:

| method | R model | Description |
|---|---|---|
| `mult_linear_linear` | `multlcmm(link=c("linear","linear"))` | multivariate continuous common latent process |
| `mult_linear_beta` | `multlcmm(link=c("linear","beta"))` | continuous + beta link; classification, likelihood, and optimization status interpreted separately |
| `mult_linear_splines` | `multlcmm(link=c("linear","5-quant-splines"))` | continuous + splines link |
| `mult_linear_thresholds` | `multlcmm(link=c("linear","thresholds"))` | continuous + ordinal link, reported through thresholds-special or bounded validation |

The multivariate FastLCMM runner records:

- `--optimizer-strategy staged`
- `--start-strategies trajectory_kmeans,residual_quantile,time_slope,link_mean,random_minit`
- `rep_loglik_trace.csv`, including initial loglik, staged loglik, final loglik, class proportions, and selectable status for each start.

## K-selection

```powershell
python validation/run_validation.py --suite k-selection --k-values 1,2,3,4 --k-methods hlme_random_intercept,lcmm_beta,mult_linear_linear,mult_linear_beta --timepoints 24 --maxiter 10 --r-workers 4
```

K-selection validation selected `K=2` by minimum BIC for both FastLCMM and R `lcmm` in the four tested methods:

| Method | Fast selected K | R selected K |
|---|---:|---:|
| `hlme_random_intercept` | 2 | 2 |
| `lcmm_beta` | 2 | 2 |
| `mult_linear_linear` | 2 | 2 |
| `mult_linear_beta` | 2 | 2 |

K=3/4 candidates are useful for observing BIC penalty, local optima, and classification stability; K=2 is the primary reported result for this validation set.

## thresholds-special

Thresholds models involve heavier integration on both R and FastLCMM sides. Validation is split by purpose into smoke, medium bounded checks, and dedicated long runs.

Smoke run:

```powershell
python validation/run_validation.py --suite thresholds-special --thresholds-subjects 10 --timepoints 24 --ng 2 --rep 1 --maxiter 10 --r-workers 4 --gh-nodes 100 --r-thresholds-nmc 100 --allow-long-thresholds-r --timeout-sec 600
```

Medium bounded check:

```powershell
python validation/run_validation.py --suite thresholds-special --thresholds-subjects 20 --timepoints 24 --ng 2 --rep 1 --maxiter 50 --r-workers 4 --gh-nodes 100 --r-thresholds-nmc 100 --allow-long-thresholds-r --timeout-sec 7200
```

Dedicated long runs should record sample size, `rep`, `maxiter`, `gh_nodes`, `r_thresholds_nmc`, R workers, and timeout. When integration accuracy or initialization differs across implementations, classification, BIC/loglik, and optimization status are interpreted separately.

## Output Files

Each method output directory contains raw results and layered summaries:

| File | Meaning |
|---|---|
| `r_summary.csv` | raw R `lcmm` summary and R-side run status |
| `comparison_summary.csv` | combined raw R and FastLCMM metrics |
| `validation_summary.csv` | main layered interpretation table |
| `classification_summary.csv` | generated and R-vs-FastLCMM classification metrics |
| `fit_statistics_summary.csv` | loglik, BIC, convergence, and likelihood diagnostics |
| `runtime_summary.csv` | R time, FastLCMM time, and speedup |
| `rep_loglik_trace.csv` | Fast repeated-start loglik distribution for local-optimum diagnostics |
| `*_postprob.csv` | R and FastLCMM posterior probabilities |
| `*_classification_compare.csv` | subject-level classification comparison |

## Summary Script

Generate a compact result table:

```powershell
python validation/collect_validation_summaries.py validation/reports/benchmarks --out validation/reports/benchmarks/compact_summary.csv
```

The script recursively reads `comparison_summary.csv` and `validation_summary.csv` and outputs method, K, BIC, convergence, classification, runtime, and layered status fields for supplementary materials or README summaries.

## Layered Fields

| Field | Example values | Meaning |
|---|---|---|
| `model_parity` | `same_model_family` | same statistical model family |
| `classification_parity` | `classification_parity`, `partial_classification_agreement`, `classification_discrepancy` | classification-level comparison |
| `likelihood_agreement` | `likelihood_agreement`, `minor_likelihood_difference`, `likelihood_or_optimization_discrepancy` | BIC/loglik-level comparison |
| `optimization_status` | `converged`, `fast_converged_r_review`, `local_optimum_review`, `optimization_review` | convergence and local-optimum interpretation |
| `runtime_status` | `faster_than_R`, `similar_runtime`, `slower_than_R` | runtime comparison |

Manuscripts and README summaries should cite the layered conclusions in `validation_summary.csv` together with raw values in `comparison_summary.csv`.

## True-K validation

The R-reference protocol remains K2-centered. Higher-K software functionality
is evaluated against generated truth:

```powershell
python validation/benchmarks/full_model_matrix/scripts/run_matrix.py --single-input <single.csv> --multi-input <multi.csv> --out validation/reports/full_model_matrix/true_k_n100_nonthreshold --k-values 2,3,4,5 --rep 5 --single-maxiter 30 --multi-maxiter 30 --device cuda --dtype float64 --seed 20260710
```

The retained protocol uses the same 30-iteration budget for every single-marker
and multivariate K2-K5 cell. This replaces the earlier 10-iteration single-marker
gate rather than treating K3 `lcmm_beta` as a model-specific exception.

Four-marker K-selection truth recovery is handled by
`validation/benchmarks/simulation_truth_recovery/`. Generated labels are
dropped before fitting and rejoined by subject ID after fitting.

## Lightweight Regression Checks

```powershell
python tests/smoke_python_api.py
Rscript --vanilla r/smoke_test.R
python -m pytest tests -q
```

Python smoke checks import, generated data, small CPU `hlme()`, and posterior output. R smoke can use `FASTLCMM_PYTHON` and `PYTHONPATH` to point to the source tree when `reticulate` is installed.

Small fast-only `mult_linear_beta` regression:

```powershell
python validation/run_validation.py --suite multi --multi-methods mult_linear_beta --subjects 20 --timepoints 8 --ng 2 --rep 1 --maxiter 12 --skip-r --device cpu --gh-nodes 5 --timeout-sec 600 --out-root <scratch-output-root>
```

This check verifies output structure and optimization notes rather than serving as a formal R-vs-FastLCMM claim.

## Thresholds Validation Strategy

1. **Smoke**: `thresholds-subjects=10`, `rep=1`, `maxiter=10`, small `gh_nodes/r_thresholds_nmc`; confirms path and output structure.
2. **Medium bounded check**: `thresholds-subjects=20`, `rep=1`, `maxiter=50`; checks matched integration and R convergence status.
3. **Dedicated long run**: used for supplementary or focused performance tables; records timeout, R workers, integration points, and stopping conditions.

If an R thresholds run times out or returns `conv=2`, the result is interpreted under `optimization_status` or `runtime_status` with integration settings reported.

## `lcmm_thresholds` rep=50 Result

Single-marker `lcmm_thresholds` was validated at `n=500, timepoints=24, K=2, rep=50, maxiter=10, r-workers=4`.

| Metric | FastLCMM | R `lcmm` |
|---|---:|---:|
| loglik | `-13883.182319` | `-13883.141128` |
| BIC | `27828.511315` | `27828.428338` |
| conv | `1` | `1` |
| runtime | `62.03 s` | `780.53 s` |
| speedup | `12.58x` |  |
| R-vs-Fast ARI/aligned | `1.0 / 1.0` |  |
| BIC diff Fast-R | `0.082977` |  |

Layered conclusion: `model_parity=same_model_family`, `classification_parity=classification_parity`, `likelihood_agreement=likelihood_agreement`, `optimization_status=converged`, and `runtime_status=faster_than_R`.

## `mult_linear_thresholds` Scope

`mult_linear_thresholds` remains a thresholds-special bounded/supplementary validation case. Additional evidence should start from bounded settings such as `n=20, rep=5, maxiter=50, r_thresholds_nmc=100`, then scale according to runtime and convergence behavior.
