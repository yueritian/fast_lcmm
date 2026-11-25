<p align="center"><img src="docs/assets/logo.png" alt="FastLCMM logo" width="520"></p>

# FastLCMM

**Development checkout with multivariate standard errors.**
The fitted-model paper baseline remains
[v1.1.1.dev1](https://github.com/yueritian/fast_lcmm/tree/v1.1.1.dev1).
FastLCMM implements latent class mixed models and latent process mixed models in
Python/PyTorch. It combines analytic Gaussian random-effect marginalization,
exact aggregation for common-random-intercept models, automatic differentiation
and multi-start search on CPU or a compatible CUDA device.

The fitting modules retain that baseline; the development checkout adds
post-fit inference without changing likelihoods or search. The package version
remains `1.1.1.dev1` pending a separate release: record the Git commit when using
the new module. See [release notes](RELEASE.md), [citation](CITATION.cff) and the
[replication guide](replication/README.md).

## Installation

Python 3.11 is recommended for the pinned replication environment. CPU execution
does not require R or CUDA. Install a suitable PyTorch build first, then:

```text
git clone https://github.com/yueritian/fast_lcmm.git
cd fast_lcmm
git checkout main
python -m pip install -e ".[dev,validation]"
python -m pip install -r replication/requirements-replication.txt
```

Tested numerical versions are in
[requirements-public-pinned.txt](replication/requirements-public-pinned.txt).
PyTorch 2.11.0+cu130 and CUDA 13.0 describe the GPU performance environment;
CPU execution does not require that GPU setup.

## Minimal CPU example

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

`B` supplies the lower-class model used to initialize the search. Results expose
log-likelihood, BIC, posterior classification and per-start diagnostics. The
[two-marker example](paper/examples/two_marker_example.py) generates its own input.

## Multivariate parameter uncertainty

The development module supports observed-information standard errors for
continuous multivariate models with a shared random intercept and linear,
beta or I-spline links. Use the fitted object and its original input:

```python
from fast_lcmm.inference_mult import infer

uncertainty = infer(fitted, original_data, subject="ID")
if uncertainty.status == "ok":
    print(uncertainty.coef_table())
    covariance = uncertainty.vcov(scale="reported")
```

The coefficient table includes numerical status and any weak-information
warnings. This calculation does not refit the model. See the
[inference guide](docs/multivariate_inference.md) for coordinates, supported
scope, intervals and failure states. A complete CPU example runs explicitly:

```text
python paper/examples/two_marker_example.py --fit --out replication_results/example
```

The nonlinear K=1-3 example can take several minutes. It saves each completed
model and a progress log before starting the next K. Use `--model` and `--input`
to recompute SE from a completed local model without refitting.

## Model scope

| Entry point | Purpose | Paper validation |
|---|---|---|
| `hlme()` | Gaussian single-outcome models, random intercept/slope, class-membership covariates | Continuous K=2 references |
| `lcmm()` | Single-outcome latent process; linear, beta, I-spline or threshold links | Continuous links; ordinal interfaces are outside the paper's continuous profile |
| `multlcmm()` | Multiple markers sharing a latent process; repeated starts and optional retained modes | Continuous linear/beta/I-spline, saved-state checks, four-marker scale |

Exact-aggregation performance results concern the common random intercept path.
See the [English](docs/en/02_api_reference.md) and
[Chinese](docs/zh/02_api_reference.md) API guides for broader implementation scope.
Joint longitudinal-survival models, multivariate class-membership covariates and
prediction intervals are not provided. Multivariate residual `sigma` is not a
parameter standard error; parameter uncertainty is reported by the separate
inference module. The optional R interface uses [reticulate](r/README.md).

## Replication

Use a new output directory for each run. The representative profile is CPU-only
and does not start R:

```text
python replication/run_default.py --out replication_results/my_quick_run
```

The complete public numerical route regenerates inputs and imports current
source. The nonlinear profile is a separate group:

```text
python replication/run_public.py --group all --device cpu --engine current --out replication_results/my_public_run
python replication/run_full.py --scope nonlinear --out replication_results/my_nonlinear_run
```

| Verified profile | Recorded result |
|---|---|
| Public numerical reference | 13/13; converged Fast/R references, ARI=1, absolute BIC differences below 0.001 |
| Known-class simulation | 30/30 audited; nine prespecified grids select generating K, selected ARI=1 |
| Nonlinear models | 12/12; original-row likelihood, total score, information and posterior checks |
| Public scale | 6,000 units, 240,000 rows, four markers; K=1–5 audited, BIC selects K=4 |
| Independent device | Public CPU/nonlinear/GPU profiles passed with the same 20 engine modules |
| Delivery checks | 16/16 logging, resource and resume tests; no failures or skips |

These results concern the declared models, grids, budgets and hardware. Cached
R numerical references do not create new paired speed ratios when reused with
new FastLCMM times. [Evidence](replication/evidence/) identifies each run.

GPU protocols, resource limits and provenance-checked recovery are described in
[replication/README.md](replication/README.md). CPU launch checks require
2.75 GiB available RAM; larger GPU workflows require 3.25 GiB, with 3.5 GiB
recommended. Jobs run sequentially and retain accepted results and logs.

### SICdb

The hourly SICdb 1.0.8 application contains 6,017 ICU admissions, 237,249 rows and
four markers. [Independent preprocessing](validation/benchmarks/sicdb_raw_pipeline/README.md)
reads authorized raw tables and checks three analysis inputs against public
canonical numerical fingerprints. Admission-level inputs, clinical states and
posteriors are not distributed. Operators obtain their own
[SICdb access](https://physionet.org/content/sicdb/1.0.8/).

## Documentation and checks

- [English documentation](docs/en/README.md) / [中文文档](docs/zh/README.md)
- [Parameterization](docs/en/08_parameterization.md) / [参数化](docs/zh/08_parameterization.md)
- [Current and historical replication](replication/README.md)
- [Paper figures and public aggregate sources](paper/README.md)
- [Validated source manifest](replication/CURRENT_RELEASE_SOURCE.json)

The focused delivery suite does not fit models or start R:

```text
python -m pytest tests/test_job_logger.py tests/test_replication_atomic_io.py tests/test_replication_resource_resume.py -q
```

Other [tests](tests/README.md) include numerical fits and longer statistical
checks. The immutable [reference archive](paper/replication/fastlcmm_current_20261013_233732/)
contains historical drivers, public synthetic inputs and numerical references.
Archived engines are selected explicitly.

## Citation and license

[CITATION.cff](CITATION.cff) identifies the tagged fitting baseline
[v1.1.1.dev1](https://github.com/yueritian/fast_lcmm/tree/v1.1.1.dev1).
For this subsequent development checkout, additionally record the Git commit
and [source manifest](replication/DEVELOPMENT_SOURCE.json). Add the manuscript
citation when published. The baseline tag is retained unchanged.

FastLCMM uses [Apache License 2.0](LICENSE), compatible with GPLv3. R `lcmm` is a
separately installed reference implementation, not a Python runtime requirement.







