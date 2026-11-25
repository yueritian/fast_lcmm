# 04 Generated Data and Public Data Boundaries

Dated public synthetic references and aggregate evidence under `paper/replication/` and `replication/evidence/` are explicit repository exceptions to the ordinary generated-output policy below. Clinical records and fitted clinical states remain excluded.

FastLCMM public validation uses synthetic/generated data. Generation scripts fix random seeds, sample sizes, timepoints, class structure, and noise settings so that model parity, classification parity, BIC/loglik comparison, and runtime comparison can be reproduced without access to private data.

## Public Repository Contents

| Content | Committed | Description |
|---|---|---|
| data generation scripts | yes | `validation/benchmarks/generated_data/` |
| R reference scripts | yes | `validation/benchmarks/*/reference.R` |
| FastLCMM benchmark runners | yes | `validation/benchmarks/*/run_fast_lcmm.py` |
| validation protocol | yes | `validation/README.md` and `docs/en/05_validation_protocol.md` |
| generated CSV/parquet files | no | generated locally by users |
| benchmark logs/results | no | written by default under `validation/reports/benchmarks/` |

## Data Types Not Committed

The public GitHub repository should not contain:

- non-public or access-controlled clinical data;
- local derived parquet/csv files;
- subject-level research outputs;
- examples that require machine-specific absolute paths;
- private data-processing artifacts from downstream projects.

## Data Generation Command

Generate synthetic data only:

```powershell
python validation/run_validation.py --suite single --generate-data --skip-r --skip-fast --subjects 500 --timepoints 24
```

Generate a true-K dataset for the model-family matrix:

```powershell
python validation/benchmarks/generated_data/generate_data.py --subjects 100 --timepoints 24 --classes 4 --seed 20260712
```

`--classes` supports K2-K5. K2 preserves the original public R-reference DGP;
additional classes are used for FastLCMM truth-based functionality checks.

Generated data are written to:

```text
validation/data/generated/
```

This directory is ignored by default.

## Reproducibility Principles

Public benchmarks should record:

- FastLCMM version / commit;
- Python, PyTorch, CUDA or CPU information;
- R version and `lcmm` version;
- random seed;
- `subjects`, `timepoints`, `ng`, `rep`, `maxiter`;
- optimizer strategy and start strategies;
- R workers;
- timeout settings;
- layered conclusions from `validation_summary.csv`.

## Downstream Real-World Data Applications

Real medical data applications should live in the corresponding data projects, where extraction, cleaning, and cohort construction are controlled. The FastLCMM repository is the modeling engine and public synthetic-validation repository. Downstream projects can call the FastLCMM API, but controlled data and subject-level outputs should not be copied into the public FastLCMM repository.
