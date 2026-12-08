# CPU device reproduction for FastLCMM 1.2.1

The fixed numerical source is tag `v1.2.1`, commit
`01f58dee2577469bc73ec7cbc830f93f602ca281`. The CPU reproduction uses the
published wheel and the versions in `requirements-public-pinned.txt`.
R, CUDA and SICdb access are not required.

## Verified results

An independent Windows 10 installation on an Intel i7-7700 (4 cores,
8 logical threads, 31.94 GiB RAM) used Python 3.11.14, PyTorch 2.11.0+cpu,
NumPy 1.26.4, pandas 2.3.3 and SciPy 1.16.3. Computation used one CPU
thread and float64.

| Scope | Result |
| --- | --- |
| Wheel installation and source identity | All 24 Python module checksums matched the release |
| Source, SE, API and delivery contracts | 102 passed; no failures, errors or skips |
| Saved public model inference | All 10 comparisons passed; nine `ok` and one `ok_weak_information` |
| Maximum covariance comparison error | 2.3975921713906967e-7 |
| Public example, K=1–3 | All converged; maximum absolute BIC difference 1.687112671788782e-10 |
| Newly fitted K=2 parameter SE | Maximum relative difference 4.112705366521988e-6; median 1.2765836994105984e-6 |
| Newly fitted K=2 classification | ARI = 1 |

Covariance comparison error is the matrix infinity norm of the difference
divided by `max(1, infinity_norm(reference))`, maximized over estimated,
reported and derived coordinates. The saved-state comparisons retain the
[interval comparison policy](ACCEPTANCE_POLICY.md) and weak-information flags.
Contract tests are software checks, not additional statistical model fits.

The public example has 60 units, 300 rows and two markers, with linear/beta
links, quadratic time effects and a common random intercept. Generation seed
is 88403 and fitting seed is 88691. K=1 uses one start; K=2 and K=3 use five
starts, `maxiter=80`, and `search_branches=2`.

## Entry points

From a clean checkout and installed numerical dependencies:

```text
python replication/validate_release.py --out replication_results/release_checks
python paper/examples/two_marker_example.py --fit --out replication_results/example
```

The example saves each completed model before starting the next K. Its
saved-model route computes K=2 output and SE without invoking a fitter:

```text
python paper/examples/two_marker_example.py --model TRUSTED_K2.pt --input ORIGINAL.csv --out NEW_DIR
```

The portable acceptance package additionally includes the ten public saved
models, their original inputs and fixed reference results. Its `run_checks.py`
provides installation checks, contracts, saved-state inference and the fresh
example. `device_acceptance_runner.py` is the source of this controller;
running it directly also requires the portable package's inputs and manifest.

## Checkpoints and measured time

The independent installation first generated the public input and completed
K=1 and K=2. K=3 and K=2 post-processing were completed by continuing from
those exact checkpoints. Input, seed, search settings, source and references
were unchanged. These executions jointly establish numerical reproduction;
the original invocation's timeout record is retained.

| Recorded operation | Seconds | Sampled peak process-tree RSS, MiB |
| --- | ---: | ---: |
| K=3 continuation, complete worker process | 1547.230 | 372.01 |
| K=2 post-processing and numerical comparisons | 24.504 | 315.73 |

The K=3 worker's fitting and model-save timer was 1525.635 seconds. The
previous run reached the K=2 checkpoint at cumulative example timer 820.682
seconds. These timers have different boundaries and are not a single
end-to-end benchmark. RSS was sampled every two seconds.

The original portable controller assigns 1800 seconds to the entire example,
including K=1–3 and post-processing. That invocation timed out. A separate
continuation used 1800 seconds for K=3 and 300 seconds for post-processing;
both completed. This establishes completion under the declared staged
budgets, not completion of the original shared 1800-second invocation.

For an interrupted portable run, retain the output directory, completed model
files, manifests and all attempts. The separately supplied continuation
package verifies the original K=1/K=2 checkpoint hashes, times K=3 separately,
then calls the original example and comparison functions for post-processing.
Use the matching continuation package and its instructions. A later
post-processing retry can reuse a completed K=3; do not overwrite or discard
earlier attempts.

## Evidence

[RESULTS.json](evidence/independent_cpu_20261208/RESULTS.json) records the
aggregate numerical results and input/result archive checksums. The complete
logs include environment records, per-stage status, resource samples,
optimizer-stage events, input comparisons, BIC comparisons and SE/ARI
comparisons. Historical run statuses and execution budgets remain separate.
The distributed inputs and model checkpoints are synthetic; SICdb-derived
records and clinical model objects are not included.
