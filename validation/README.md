# Validation

> Paper baseline `v1.1.1.dev1`: current-source entry points, pinned environment and evidence are described in [replication/README.md](../replication/README.md). The individual legacy suites below retain their own inputs and protocols.


This directory contains reproducible R-vs-FastLCMM validation programs. R
`lcmm` is used as a reference implementation for model structure,
classification, fit statistics, and runtime. The validation system does not
treat pass/fail as a sufficient scientific conclusion; it writes layered
summary tables for interpretation.

Generated data and benchmark outputs are intentionally ignored by Git. The
repository should contain scripts, generation parameters, and report templates;
large generated CSV files and local logs are created during validation runs.

## Suites

| Suite | Purpose |
|---|---|
| `single` | Default non-threshold single-marker `hlme` / `lcmm` validation cases |
| `multi` | Default non-threshold multivariate common latent process cases |
| `scale` | Size benchmark, typically `n=500,1000,2000` |
| `difficulty` | Classification overlap benchmark: easy, moderate, hard |
| `k-selection` | K=1,2,3,4 comparison |
| `thresholds-special` | Small, timeout-controlled multivariate thresholds run |

Extended validation blocks:

| Path | Purpose |
|---|---|
| `benchmarks/r_lcmm_reference/` | K2 R-reference anchor and interpretation rules |
| `benchmarks/full_model_matrix/` | true-K K2-K5 software-family validation |
| `benchmarks/simulation_truth_recovery/` | hidden-label four-marker truth recovery |
| `benchmarks/scalability/` | runtime and feasibility evidence definition |
| `benchmarks/sicdb_showcase/` | ICU-scale benchmark scripts without clinical data |

## Main Commands

Single-marker validation, default non-threshold methods:

```powershell
python validation/run_validation.py --suite single --subjects 500 --timepoints 24 --ng 2 --rep 50 --maxiter 10 --r-workers 4
```

Multivariate validation:

```powershell
python validation/run_validation.py --suite multi --subjects 500 --timepoints 24 --ng 2 --rep 50 --maxiter 10 --r-workers 4
```

The multivariate FastLCMM runner defaults to `--optimizer-strategy staged` and
`--start-strategies trajectory_kmeans,residual_quantile,time_slope,link_mean,random_minit`. Use
`rep_loglik_trace.csv` to audit which repeated start found the selected
solution and whether local optima remain.

Thresholds smoke run:

```powershell
python validation/run_validation.py --suite thresholds-special --thresholds-subjects 10 --timepoints 24 --ng 2 --rep 1 --maxiter 10 --r-workers 4 --gh-nodes 100 --r-thresholds-nmc 100 --allow-long-thresholds-r --timeout-sec 600
```

For medium thresholds checks, increase the R/Fast iteration budget before
interpreting R-vs-Fast parity. For example, `--thresholds-subjects 20
--maxiter 50` avoids treating an R `conv=2` local fit as the reference target.

Single-marker thresholds should also be launched explicitly:

```powershell
python validation/run_validation.py --suite single --single-methods lcmm_thresholds --subjects 500 --timepoints 24 --ng 2 --rep 50 --maxiter 10 --r-workers 4 --timeout-sec 7200
```

Long multivariate thresholds R runs should only be launched after an explicit
run plan is agreed, because this path can take hours even at modest sample
sizes.

## Output

Results are written under:

```text
validation/reports/benchmarks/
```

Each method should produce:

- `r_summary.csv` when R is run;
- `comparison_summary.csv`;
- `validation_summary.csv`;
- `classification_summary.csv`;
- `fit_statistics_summary.csv`;
- `runtime_summary.csv`;
- `rep_loglik_trace.csv` when repeated-start traces are available;
- R and FastLCMM posterior probability files;
- subject-level classification comparison files;
- run logs.

## Interpretation

Use `validation_summary.csv` as the main human-facing table. It reports:

- `model_parity`
- `classification_parity`
- `likelihood_agreement`
- `optimization_status`
- `runtime_status`

For `mult_linear_beta`, classification parity and BIC agreement must be
interpreted separately. If classification agrees but independent FastLCMM
optimization reaches a nearby local optimum with higher BIC, report the case as
classification-level parity with optimization-level discrepancy.
