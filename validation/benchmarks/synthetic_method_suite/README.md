# Synthetic Single-Marker Method Suite

This suite validates the implemented single-marker `hlme` and `lcmm` workflows against R `lcmm` on generated longitudinal data.

Default non-threshold methods:

- `hlme_random_intercept`
- `hlme_random_slope`
- `hlme_classmb`
- `lcmm_linear`
- `lcmm_beta`
- `lcmm_splines`

Preferred entry point:

```powershell
python validation/run_validation.py --suite single --subjects 500 --timepoints 24 --ng 2 --rep 50 --maxiter 10 --r-workers 4
```

Run `lcmm_thresholds` explicitly when threshold-link evidence is needed:

```powershell
python validation/run_validation.py --suite single --single-methods lcmm_thresholds --subjects 500 --timepoints 24 --ng 2 --rep 50 --maxiter 10 --r-workers 4 --timeout-sec 7200
```

Each method writes R output, fast_lcmm output, classification agreement, ARI, log-likelihood, BIC, and elapsed fitting time to `validation/reports/benchmarks`.
