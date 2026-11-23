# Tests

`tests/` contains lightweight automated checks for package integrity and basic model behavior. These tests are designed to run quickly in continuous integration and do not replace the R parity workflow under `validation/`.

| File | Scope |
|---|---|
| `smoke_python_api.py` | direct user-facing Python smoke check; runnable without pytest |
| `test_public_api.py` | verifies public imports and package exports |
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
