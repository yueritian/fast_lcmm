<p align="center"><img src="https://raw.githubusercontent.com/yueritian/fast_lcmm/v1.2.3/docs/assets/logo.png" alt="FastLCMM logo" width="520"></p>

# FastLCMM

FastLCMM fits latent class mixed models and latent process mixed models in
Python/PyTorch, on CPU or CUDA. It provides multi-start fitting, posterior
classification, model comparison, and observed-information standard errors
for continuous multivariate models.

[English documentation](https://github.com/yueritian/fast_lcmm/blob/v1.2.3/docs/en/README.md) · [中文文档](https://github.com/yueritian/fast_lcmm/blob/v1.2.3/docs/zh/README.md) ·
[Replication](https://github.com/yueritian/fast_lcmm/blob/v1.2.3/replication/README.md) · [Download 1.2.3](https://github.com/yueritian/fast_lcmm/releases/tag/v1.2.3)

## Installation

Install [FastLCMM 1.2.3](https://pypi.org/project/fast-lcmm/1.2.3/) from PyPI with Python 3.11 or later. For GPU execution, select a compatible PyTorch build first.

```text
python -m pip install fast-lcmm==1.2.3
```

For a local installation, download the wheel from the [release page](https://github.com/yueritian/fast_lcmm/releases/tag/v1.2.3) and run this command in the download directory.

```text
python -m pip install fast_lcmm-1.2.3-py3-none-any.whl
```

For development or replication, install the tagged checkout instead:

```text
git clone https://github.com/yueritian/fast_lcmm.git
cd fast_lcmm
git checkout v1.2.3
python -m pip install ".[dev,validation]"
```

R is needed only for R reference runs. The [replication guide](https://github.com/yueritian/fast_lcmm/blob/v1.2.3/replication/README.md)
lists additional dependencies, tested versions and execution profiles.

## Fit a model

```python
from fast_lcmm import hlme, simulate_lcmm, summarytable

data = simulate_lcmm(
    n_subjects=50, n_timepoints=10, n_classes=2, seed=42
).drop(columns=["true_class"])
m1 = hlme(
    data=data, fixed="Y ~ Time", subject="ID", ng=1,
    random="~ 1", rep=1, maxiter=100, seed=13,
    device="cpu", dtype="float64", verbose=False
)
m2 = hlme(
    data=data, fixed="Y ~ Time", subject="ID", ng=2,
    mixture="~ Time", random="~ 1", B=m1, rep=5, maxiter=100,
    seed=13, device="cpu", dtype="float64", verbose=False
)
print(summarytable(m1, m2))
print(m2.pprob.head())
```

`B=m1` initializes the class search from the single-class fit. The result
contains fit statistics, posterior probabilities and per-start diagnostics.
Set `device="cuda"` to use a compatible GPU.

## Models and inference

| Entry point | Models |
|---|---|
| `hlme()` | Gaussian single-outcome models; random intercepts/slopes; class-membership covariates |
| `lcmm()` | Single-outcome latent process models; linear, beta, I-spline and threshold links |
| `multlcmm()` | Multiple markers sharing a latent process; marker-specific links |
| `inference_mult.infer()` | Observed-information covariance, SE and intervals for continuous shared-random-intercept multivariate models |

Fixed effects use an intercept and contiguous raw powers of one time variable,
up to degree five. Additional trajectory covariates and partial mixtures are
unsupported. Single-outcome class-membership covariates use `classmb`.

The shared-random-intercept path uses exact aggregation. The
[API reference](https://github.com/yueritian/fast_lcmm/blob/v1.2.3/docs/en/02_api_reference.md) describes formulas, parameterization
and supported options. The optional [R interface](https://github.com/yueritian/fast_lcmm/blob/v1.2.3/r/README.md) uses reticulate.

For multivariate parameter uncertainty, supply the fitted model and original input:

```python
from fast_lcmm.inference_mult import infer

uncertainty = infer(fitted, original_data, subject="ID")
if uncertainty.status == "ok":
    print(uncertainty.coef_table())
    covariance = uncertainty.vcov(scale="reported")
```

This computes observed information without refitting. Numerical status and
weak-information handling are described in the [inference guide](https://github.com/yueritian/fast_lcmm/blob/v1.2.3/docs/multivariate_inference.md).
The [two-marker example](https://github.com/yueritian/fast_lcmm/blob/v1.2.3/paper/examples/two_marker_example.py) generates input,
fits K=1–3, saves each completed model and reports K=2 SE:

```text
python paper/examples/two_marker_example.py --fit --out replication_results/example
```

## Replication and tests

Use a fresh output directory for each run:

```text
python -m pip install -r replication/requirements-replication.txt
python replication/validate_release.py --out replication_results/release_checks
python replication/run_default.py --out replication_results/default_cpu
```

`validate_release.py` checks source identity, SE/API behavior, logging and
recovery without fitting models or starting R. `run_default.py` performs
representative CPU fits. The [complete protocols](https://github.com/yueritian/fast_lcmm/blob/v1.2.3/replication/README.md)
cover public numerical agreement, known-class recovery, nonlinear models,
scale and CPU/GPU comparisons. [Recorded evidence](https://github.com/yueritian/fast_lcmm/blob/v1.2.3/replication/evidence/)
includes input, source, seed, hardware and timing information.

The hourly SICdb application uses 6,017 ICU stays, 237,249 rows and four markers.
Authorized users can rebuild inputs with the [standalone preprocessing program](https://github.com/yueritian/fast_lcmm/blob/v1.2.3/validation/benchmarks/sicdb_raw_pipeline/ACCESS.md)
after obtaining their own [SICdb 1.0.8 access](https://physionet.org/content/sicdb/1.0.8/).
Clinical records and clinical fitted objects are not distributed.

## Documentation and checks

- [English documentation](https://github.com/yueritian/fast_lcmm/blob/v1.2.3/docs/en/README.md) / [中文文档](https://github.com/yueritian/fast_lcmm/blob/v1.2.3/docs/zh/README.md)
- [Parameterization](https://github.com/yueritian/fast_lcmm/blob/v1.2.3/docs/en/08_parameterization.md) / [参数化](https://github.com/yueritian/fast_lcmm/blob/v1.2.3/docs/zh/08_parameterization.md)
- [Tests](https://github.com/yueritian/fast_lcmm/blob/v1.2.3/tests/README.md) and [validation suites](https://github.com/yueritian/fast_lcmm/blob/v1.2.3/validation/README.md)
- [Figure sources and reference archive](https://github.com/yueritian/fast_lcmm/blob/v1.2.3/paper/README.md)
- [Source and wheel checksums](https://github.com/yueritian/fast_lcmm/blob/v1.2.3/replication/RELEASE_SOURCE.json)

## Citation and license

[CITATION.cff](https://github.com/yueritian/fast_lcmm/blob/v1.2.3/CITATION.cff) identifies FastLCMM 1.2.3, including fitting and
multivariate inference. Use the fixed tag and source manifest when citing
the software.

FastLCMM is distributed under the [Apache License 2.0](https://github.com/yueritian/fast_lcmm/blob/v1.2.3/LICENSE).
