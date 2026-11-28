# Tests

`tests/` includes import, analytic numerical, optimizer and model-fitting tests.
The full suite can fit models and take longer than a smoke check. It does not
replace the R parity workflow under `validation/`.

For a CPU-only inference and delivery check without benchmark fits or R:

```text
python replication/validate_release.py --out replication_results/release_checks
```

| File | Scope |
|---|---|
| `smoke_python_api.py` | direct user-facing Python smoke check; runnable without pytest |
| `test_public_api.py` | verifies public imports and package exports |
| `test_inference_mult.py` | analytic information, inference states and coordinate transforms |
| `test_release_source.py` | source identity and metadata-only saved-fit compatibility |
| `test_single_outcome_smoke.py` | small `hlme()` fit check |
| `test_validation_summary_schema.py` | locks layered validation status fields |
| `test_p5_epoce.py` | `epoce()` and `Diffepoce()` smoke check |
| `test_p6_multlcmm.py` | small `multlcmm()` common-latent-process fit check |

Run the direct smoke check:

```powershell
python tests/smoke_python_api.py
```

Run the automated tests:

```powershell
python -m pytest tests -q
```

Use `validation/` for R `lcmm` comparison scripts, classification agreement, BIC/loglik parity, runtime reports, and benchmark outputs.
