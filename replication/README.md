# FastLCMM 1.2.3 replication

Install the fixed `v1.2.3` source or its wheel. This package contains fitting,
classification, model comparison and observed-information inference together.
`RELEASE_SOURCE.json` lists the current source and wheel checksums.

Download the [manuscript replication archive](https://github.com/yueritian/fast_lcmm/releases/tag/v1.2.3)
for the exhibit index, synthetic saved models and figure inputs. The
[access guide](../validation/benchmarks/sicdb_raw_pipeline/ACCESS.md) covers
the additional steps for authorized SICdb analyses.

## Verifying the source

Run `python replication/encoding_provenance.py` to check the original and
current hashes of converted files. ENCODING.json stores offsets in the ASCII
text, replacement lengths and the original text. Restoration takes place in
memory. The check also compares Python syntax trees, accounting for version
metadata and three string defaults in two report generators. The previous
release and archive manifests are in evidence/release_1_2_2_20261211.
Use the original tag when reproducing a historical distribution byte for byte.

## Environment

Python 3.11 is the tested interpreter. Install a suitable CPU or CUDA PyTorch
build and the package, then the replication dependencies:

```text
python -m pip install ".[dev,validation]"
python -m pip install -r replication/requirements-replication.txt
```

`requirements-public-pinned.txt` records tested numerical versions. CPU paths
need no CUDA. R and lcmm are required only when explicitly running R references.

## Public fitting and inference

```text
python replication/run_public.py --generate-only
python replication/run_default.py
python replication/run_full.py --device cpu
python replication/run_full.py --scope nonlinear
python paper/examples/two_marker_example.py --fit --out replication_results/example
```

The default fitting profile is CPU-only, with a one-hour execution limit.
The full numerical profile covers 13 references and 30 simulation candidates;
the nonlinear profile covers 12 protocols. The two-marker example generates
its input, fits K=1–3, saves each completed model and reports K=2 SE. Its
`--model TRUSTED_LOCAL.pt --input ORIGINAL.csv --out NEW_DIR` route recomputes
inference from a saved model. Only load model objects from trusted sources.

```text
python -m pytest tests/test_inference_mult.py tests/test_public_api.py tests/test_release_source.py -q
python replication/inference/check_saved_inference.py --model LOCAL.pt --input ORIGINAL.csv --out NEW_DIR --require-ok --finite-difference
```

Weak-information results retain their state and diagnostics. Explicit diagnostic
access uses `--allow-weak-inference --expected-status ok_weak_information`;
this does not turn the result into ordinary `ok`. See the
[inference guide](../docs/multivariate_inference.md).

## Scale and performance

```text
python replication/make_large_synthetic_data.py --out replication_results/scale_input
python replication/run_full.py --scope surrogate --manifest replication_results/scale_input/MANIFEST.json --device cpu
python replication/run_full.py --scope public-device --manifest replication_results/scale_input/MANIFEST.json
python replication/run_current_timing.py --prepare --out replication_results/timing_public
```

The independent public scale design has 6,000 units, 240,000 rows and four
markers. Its archived generators/references are resolved from
`paper/replication/fastlcmm_current_20261013_233732` in this repository, or
`replication/archive` in supported portable layouts.

Timing preparation generates two public inputs and declares 30 tasks: five
configurations and three repeats per input. It does not start R or fit a model.
Execution with `--run --max-round 1` includes both R and FastLCMM tasks; provide
`--rscript` if Rscript is not on PATH. Including 15 SICdb timing tasks requires
`--authorized-sicdb --sicdb-input LOCAL_SUBSET50.csv --sicdb-reference LOCAL_POSTERIOR.csv`.

`run_thread_baseline.py --prepare --baseline PUBLIC_DEVICE_RUN --out NEW_DIR`
checks the saved public input, K1 and five actual starts. For earlier fits, the checks reconstruct the
recorded bytes for encoding changes, compare syntax trees and normalize the
declared package-version assignment. All numerical fitting files must match. Helper checksums prevent edited
controllers from silently resuming a different protocol.

## Authorized SICdb paths

```text
python replication/run_full.py --scope small-real --help
python replication/run_full.py --scope sicdb --help
```

These routes require locally authorized input and retain individual outputs
locally. The standalone raw-data preprocessing program is documented under
`validation/benchmarks/sicdb_raw_pipeline/`. Public distribution contains
programs, synthetic inputs and aggregate results, rather than clinical records,
posteriors or clinical model states.

## Checks, logs and provenance

```text
python replication/audit_preservation.py
python replication/validate_release.py --out replication_results/release_checks
python -m pytest tests/test_job_logger.py tests/test_replication_atomic_io.py tests/test_replication_resource_resume.py -q
```

Tasks write separate progress, output, error and resource logs. Resume checks
validate input, source, seeds and protocol identifiers. The preservation audit
checks current release source, immutable reference source and 13 original
numerical CSVs. The retained reference source is selected explicitly with
`--engine archived` or an `*-archived` full-profile scope.

Aggregate evidence is under `replication/evidence/`, including repeated timing
(`timing_20261124`), inference (`inference_20261125`) and interface qualification
(`se_semantics_20261128`). Those dated records retain their original source and
version fields. `CURRENT_RELEASE_SOURCE.json`, `DEVELOPMENT_SOURCE.json` and
the older wheel document historical snapshots; `RELEASE_SOURCE.json` identifies
1.2.3. Create a source archive with `build_release_bundle.py`; it packages
exact committed files and writes a checksum manifest.

## Portable device acceptance

The historical 1.2.1 acceptance bundle includes the source, wheel and public synthetic
saved states. Its `run_checks.py` verifies installation, runs 102 contracts,
recomputes ten saved-model inference results and executes the public example.
It records all commands, attempts, numerical comparisons and resource logs.
The [comparison policy](ACCEPTANCE_POLICY.md) specifies interval coordinates.
R, SICdb access and CUDA are not required for this CPU workflow.

The [CPU device reproduction record](DEVICE_REPRODUCTION.md) gives the
verified 1.2.1 results, measured operation times and checkpoint workflow.
It distinguishes numerical reproduction completed across saved stages from
the original shared 1800-second example invocation.
