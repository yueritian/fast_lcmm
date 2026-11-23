# 01 Quick Start

This page explains how to install, check, and run `fast_lcmm` from a fresh checkout. Public repository examples use only synthetic/generated validation data and do not require private clinical datasets.

## 1. Clone the Repository

```powershell
git clone https://github.com/yueritian/fast_lcmm.git
cd fast_lcmm
git checkout v1.1.1.dev1
```

## 2. Install the Python Environment

Python 3.11 or 3.12 is recommended. CUDA is not required for smoke tests; the minimal checks can run on CPU.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e .[dev,validation]
```

For runtime and validation dependencies only:

```powershell
python -m pip install -e .[validation]
```

## 3. Optional R Reference Environment

R is only required for reference validation. It is not required to use the FastLCMM Python package. A validation environment should include R and `lcmm`:

```powershell
Rscript --vanilla -e "library(lcmm); packageVersion('lcmm')"
```

Recommended setup:

| Item | Recommendation |
|---|---|
| R | 4.5.1 or later |
| `lcmm` | 2.2.2 or later |
| R workers | 4 |

## 4. Run Python Smoke Tests and Unit Tests

Minimal Python API smoke test:

```powershell
python tests/smoke_python_api.py
```

Unit tests:

```powershell
python -m pytest tests -q
```

## 5. Minimal Python Example

```python
from fast_lcmm import hlme, postprob, simulate_lcmm

df = simulate_lcmm(n_subjects=200, n_timepoints=24, seed=20260613)

fit = hlme(
    df,
    "Y ~ Time + I(Time^2)",
    subject="ID",
    ng=2,
    random="~ 1",
    mixture="~ Time + I(Time^2)",
    rep=20,
    maxiter=10,
    device="cpu",
    dtype="float64",
    seed=13,
    verbose=False,
)

print(fit.BIC)
print(postprob(fit).head())
```

Use `device="cuda"` when a compatible CUDA environment is available. The paper replication profiles and fixed numerical versions are in [replication/README.md](../../replication/README.md).

## 6. Run Validation Commands

Generate synthetic data only, without running R or FastLCMM:

```powershell
python validation/run_validation.py --suite single --generate-data --skip-r --skip-fast --subjects 500 --timepoints 24
```

Default single-marker validation, excluding thresholds:

```powershell
python validation/run_validation.py --suite single --subjects 500 --timepoints 24 --ng 2 --rep 50 --maxiter 10 --r-workers 4
```

Default multivariate validation:

```powershell
python validation/run_validation.py --suite multi --subjects 500 --timepoints 24 --ng 2 --rep 50 --maxiter 10 --r-workers 4
```

Single-marker thresholds validation:

```powershell
python validation/run_validation.py --suite single --single-methods lcmm_thresholds --subjects 500 --timepoints 24 --ng 2 --rep 50 --maxiter 10 --r-workers 4 --timeout-sec 7200
```

Bounded multivariate `linear+thresholds` validation:

```powershell
python validation/run_validation.py --suite thresholds-special --thresholds-subjects 10 --timepoints 24 --ng 2 --rep 1 --maxiter 10 --r-workers 4 --gh-nodes 100 --r-thresholds-nmc 100 --allow-long-thresholds-r --timeout-sec 600
```

## 7. Output Locations

| Path | Description |
|---|---|
| `validation/data/generated/` | generated validation datasets |
| `validation/reports/benchmarks/` | validation outputs |

These directories are ignored by default.

## 8. Smoke Check Summary

Python API smoke test:

```powershell
python tests/smoke_python_api.py
```

R wrapper smoke test:

```powershell
Rscript --vanilla r/smoke_test.R
```

When testing directly from a source tree before installing the package, point R/reticulate to the Python executable and local `src` directory:

```powershell
$env:FASTLCMM_PYTHON="C:\path\to\python.exe"
$env:PYTHONPATH="C:\path\to\fast_lcmm\src"
Rscript --vanilla r/smoke_test.R
```

Smoke tests check package import, data generation, small-scale fitting, and posterior output. They do not replace R `lcmm` parity validation.
