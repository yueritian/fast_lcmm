# Multi-Marker Validation Suite

Runs R `lcmm::multlcmm()` and Python `fast_lcmm.multlcmm()` on generated
multi-marker common latent process data.

Regular multi-marker validation excludes the `linear+thresholds` case by
default:

```powershell
python validation/run_validation.py --suite multi --subjects 500 --timepoints 24 --ng 2 --rep 50 --maxiter 10 --r-workers 4
```

Run `linear+thresholds` separately with a small subject count and timeout:

```powershell
python validation/run_validation.py --suite thresholds-special --thresholds-subjects 10 --timepoints 24 --ng 2 --rep 1 --maxiter 10 --r-workers 4 --gh-nodes 100 --r-thresholds-nmc 100 --allow-long-thresholds-r --timeout-sec 600
```

For medium thresholds checks, use a larger iteration budget, for example
`--thresholds-subjects 20 --maxiter 50`, before interpreting R-vs-Fast
classification or BIC parity. Short R thresholds runs can stop with `conv=2`
and should be recorded as reference-optimization review rather than model
discrepancy.
