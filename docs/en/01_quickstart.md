# Quick start

## Install

For the [PyPI release](https://pypi.org/project/fast-lcmm/1.2.3/), install a suitable PyTorch build and run the following command. The import name is `fast_lcmm`.

```text
python -m pip install fast-lcmm==1.2.3
```

Use Python 3.11 for the tested replication environment. Create an isolated
environment for the fixed source:

```text
git clone https://github.com/yueritian/fast_lcmm.git
cd fast_lcmm
git checkout v1.2.3
python -m venv .venv
```

Activate the environment (`.venv\Scripts\Activate.ps1` in Windows PowerShell,
or `source .venv/bin/activate` on Linux/macOS). Install a PyTorch build suitable
for this device, then install FastLCMM:

```text
python -m pip install ".[dev,validation]"
```

## Fit on CPU

```python
from fast_lcmm import hlme, simulate_lcmm, summarytable

data = simulate_lcmm(n_subjects=50, n_timepoints=10, n_classes=2, seed=42)
data = data.drop(columns=["true_class"])
m1 = hlme(data, "Y ~ Time", subject="ID", ng=1, random="~ 1",
          rep=1, maxiter=100, seed=13, device="cpu", verbose=False)
m2 = hlme(data, "Y ~ Time", subject="ID", ng=2, random="~ 1",
          mixture="~ Time", B=m1, rep=5, maxiter=100, seed=13,
          device="cpu", verbose=False)
print(summarytable(m1, m2))
print(m2.pprob.head())
```

`B=m1` supplies the single-class fit for initialization. `ng` is the class
count and `rep` is the number of search starts. Compare fit statistics and
inspect convergence and per-start diagnostics. Use `device="cuda"` with a
compatible CUDA PyTorch installation.

## Multivariate fitting and SE

The [two-marker example](../../paper/examples/two_marker_example.py) generates
input, fits K=1–3 and reports K=2 parameter uncertainty:

```text
python paper/examples/two_marker_example.py --fit --out replication_results/example
```

It saves each completed fit. To recompute SE from a trusted local model:

```text
python paper/examples/two_marker_example.py --model MODEL.pt --input ORIGINAL.csv --out replication_results/saved_inference
```

See [multivariate inference](../multivariate_inference.md) for supported
models, covariance coordinates and numerical status.

## Checks and replication

```text
python -m pip install -r replication/requirements-replication.txt
python replication/validate_release.py --out replication_results/release_checks
python replication/run_default.py --out replication_results/default_cpu
```

The release check verifies source, SE/API and logging contracts without
fitting. The default profile runs representative CPU fits without starting R.
Use a new output directory for each command. [Full protocols](../../replication/README.md)
include numerical comparisons, simulation recovery, scale and device tests.

R is optional for Python use. For the R wrapper, see the
[R interface](07_r_interface.md); new lcmm reference runs need R and lcmm.
