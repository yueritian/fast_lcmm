# Validation protocols

## Paper experiments

The [replication guide](../../replication/README.md) provides the current
entry points for numerical agreement, known-class recovery, public scale,
CPU/GPU comparison and authorized hourly SICdb computation.

```text
python replication/run_default.py --out replication_results/default_cpu
python replication/run_full.py --device cpu --out replication_results/full_public
python replication/run_full.py --scope nonlinear --out replication_results/nonlinear
```

These commands use identified R numerical references. New R reference fits
are enabled explicitly with `run_public.py --with-r`. Fresh timing protocols
are separate from cached numerical references.

## Additional R comparison suites

The generic runner executes R and FastLCMM unless disabled. A single-outcome
example is:

```text
python validation/run_validation.py --suite single --subjects 500 --timepoints 24 --ng 2 --rep 50 --maxiter 10 --r-workers 4
```

Use `--suite multi` for multivariate comparisons. `--generate-data --skip-r
--skip-fast` generates inputs without fitting. Other suites and output files
are listed in [validation/README.md](../../validation/README.md).

Threshold-link comparisons require explicit integration and time budgets:

```text
python validation/run_validation.py --suite thresholds-special --thresholds-subjects 10 --timepoints 24 --ng 2 --rep 1 --maxiter 10 --r-workers 4 --gh-nodes 100 --r-thresholds-nmc 100 --allow-long-thresholds-r --timeout-sec 600
```

## Recorded quantities

Record input hashes, seeds, source, model formulas, K, starts, iteration and
integration budgets, hardware, software versions, convergence and elapsed
time. For classification, align labels before comparing assignments; join
simulation truth only after fitting. For speed comparisons, use matching
inputs and state exactly which initialization, search and I/O steps are timed.

Reports separate statistical model agreement, classification, likelihood,
optimization and runtime. A timeout or resource stop is recorded with its
termination reason; it is not a converged reference endpoint.
