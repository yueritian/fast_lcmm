# FastLCMM: public and full replication

## Development additions after the paper baseline

The fitting baseline below remains unchanged. This development checkout adds
[post-fit multivariate SE](../docs/multivariate_inference.md); identify it by Git
commit and `DEVELOPMENT_SOURCE.json`, not by the old tag or wheel.

`paper/examples/two_marker_example.py --fit --out NEW_DIR` demonstrates fitting,
classification and SE. `--model TRUSTED_LOCAL.pt --input ORIGINAL.csv --out NEW_DIR`
recomputes inference without fitting. Only load saved Python objects you trust.

The current timing controller now prepares public inputs from checked-in
synthetic generators. Preparation launches no R or model fit:

```text
python replication/run_current_timing.py --prepare --out replication_results/timing_public
```

This declares 30 public tasks (two inputs, five configurations, three repeats).
Execution is separate: `--run --max-round 1` starts both R and FastLCMM tasks and
requires an installed R/lcmm environment. Supply `--rscript` if Rscript is not on
PATH. To include the 15 SICdb tasks, preparation additionally requires
`--authorized-sicdb --sicdb-input LOCAL_SUBSET50.csv --sicdb-reference LOCAL_POSTERIOR.csv`.
These local files are not distributed. The historical 45-task results retain
their original protocol and source checksums.

`run_thread_baseline.py --prepare --baseline PUBLIC_DEVICE_RUN --out NEW_DIR`
uses a prior public device run's input, K1 and actual five starts. It verifies
every baseline fitting module while recording any additive post-fit module.
Changing a fitting source still prevents preparation. Do not use edited helpers
to silently resume earlier frozen runs.

The latest author manuscript integrates the SE results after v13. The legacy
`build_bundle.py` v6–v13 profiles and `run_figures.py` describe their dated
bundles; they are not a complete v18 submission builder. The final manuscript
package needs a separate table/figure crosswalk and acceptance check. Current
timing and inference aggregate evidence is under `evidence/timing_20261124/`
and `evidence/inference_20261125/`.


Chinese new-device instructions: [2026-11-22 Codex执行说明](../给新设备Codex的复现说明_20261122.md).

The historical bundled Chinese manuscript is the **v13 current-release verification revision**: synthetic correctness
and search (Section 3.1), synthetic performance and public scale (Section 3.2),
then SICdb hourly applications (Section 3.3). The v7 section order is retained. Table7/Figure4 and Table8 now use the new independent
6,000-unit/240,000-row public design; other experimental results and model source are unchanged. The crosswalk and row-preservation
checks are in `paper/tables/validation_20261023_structured/STRUCTURE_MAP.json`;
new public-result provenance is in `paper/tables/validation_20261023_independent/NEW_BENCHMARK_PROVENANCE.json`.

## Current release:1.1.1.dev1

The reviewed beta repair is integrated into the two production modules; the version metadata also advances to1.1.1.dev1. `CURRENT_RELEASE_SOURCE.json` records the current20 module hashes and the matching `wheels/fast_lcmm-1.1.1.dev1-py3-none-any.whl`. The historical archive is immutable.

- `run_full.py --scope nonlinear` now validates the **current release**, using the original12 public protocols, inputs, budgets and independent auditors.
- `run_full.py --scope nonlinear-archived` runs the earlier frozen engine for historical comparison.
- `run_full.py --scope sicdb` and `--scope small-real` use the current source with the frozen input guard and unchanged declared protocols. Supply `--input`, `--authorized-sicdb`, and optionally `--audit-report`; their outputs remain restricted. The older full-data route is available as `--scope sicdb-archived` with its original options. The `device` route remains historical and is labeled separately.
- The default/full public Table3/4 and Figure3 route now imports the current repository model engine. Historical protocols, inputs and R references remain fixed. Use `run_public.py --engine archived` or `run_full.py --scope public-archived` for the recorded historical engines. New current-version results are stored separately; old timings and tables are not relabeled.
- `audit_preservation.py` verifies current release20 modules, historical20 modules and original13 numeric CSVs against their separate manifests.
- Independent CPU installation on the second device passed the full43-task public profile. The repaired eight beta cases also passed on that device, with production hashes identical to this release except for the metadata-only version increment. New local current-entry acceptance is recorded separately.

The current-source public profile was actually fitted and audited on 2026-11-21–22:
13/13 numerical comparisons, 30/30 simulation candidates and 9/9 BIC recovery grids
passed. The CUDA scale chain K=1–5 and a fresh, same-session CPU/GPU pair also
passed. Curated results are in `evidence/current_release_20261121/`. These new
measurements are separate from the historical manuscript times; no R was rerun.

## Historical evidence:2026-10-23–24

- CUDA-hidden CPU default: completed in 208.24 s, installation excluded.
- Complete numerical coverage accepted in two groups: 13 model references and
  30 simulation candidates; 9/9 BIC-selected generated K, selected ARI=1.
- New generated full-size GPU chain: K=1–5 all passed independent raw-row audits,
  28.47 min total fitting. Public same-five-start CPU/GPU ratio: 1.83597.
- Seven newly measured R configurations passed paired endpoint checks. With cl=8,
  R/Fast GPU workflow ratios were 0.351 (N=500 single outcome), 5.373 (N=500 two
  outcomes), and 7.483 (authorized SICdb N=50). Thus R won the single-outcome case.
- Three nproc=16 configurations were not launched: the 4.02 GiB launch estimate
  exceeded the declared 3 GiB process-tree budget. These are not nonconvergence.
- All 20 model modules and 13 original numerical CSVs were unchanged. Six original
  PNG figures were rebuilt from aggregate CSVs with identical hashes.

See `evidence/` for new aggregate tables and acceptance records. The independent i7-7700/RTX3060 device used separate CPU and CUDA environments. CPU PyTorch2.11.0+cpu and the full43-task numerical profile passed; report and aggregate evidence are provided separately from the author's CUDA-hidden tests.

This directory executes explicitly identified current and archived implementations. Historical protocols and reference results remain unchanged.
No SICdb records, admission-level derived inputs, fitted clinical objects or posterior
labels are distributed. No output is silently substituted for a newly fitted result.

## Installation and entry points

Use Python >=3.11. In a fresh environment, first install a suitable CPU PyTorch
build for CPU-only replication (CUDA is optional). From the repository root install
the package with `python -m pip install .`, then run
`python -m pip install -r replication/requirements-replication.txt` for monitoring,
Parquet I/O and protocol dependencies. Record the installation time separately
from the script wall-clock time. For the portable bundle, `replication/archive/`
contains the archived sources and public references; in this repository the same
immutable materials are resolved in `paper/replication/fastlcmm_current_20261013_233732`.
`requirements-public-pinned.txt` records the tested numerical dependency versions;
Python 3.11 is recommended for that pinned environment. Install the desired
PyTorch 2.11.0 CPU/CUDA build before applying that file.
The included `replication/wheels/fast_lcmm-1.1.1.dev1-py3-none-any.whl` provides an
alternative package installation; its 20 Python model modules were checked byte
for byte against the source. Dependencies remain separately required. The wheel
build did not change the author's installed environment.

```text
python replication/run_public.py --generate-only
python replication/run_default.py
python replication/run_full.py --device cpu
python replication/run_full.py --device cuda
python replication/run_full.py --scope nonlinear --out ../nonlinear_results
python replication/run_full.py --scope surrogate --manifest ../public_scale_input/MANIFEST.json --device cuda
python replication/run_full.py --scope public-device --manifest ../public_scale_input/MANIFEST.json
```

Each invocation creates a new results directory. Use `--out PATH` to name it; the
directory must not already exist. Scripts print input hashes, seeds, actual elapsed
time, dependency versions and the table/figure coverage. `RUN_SUMMARY.json` records
the terminal status; `PROGRESS.json` records each accepted task. Per-task stdout,
stderr, resource samples and exit reasons remain under `jobs/`, even after failure.
Cancellation never deletes earlier outputs. Stop the controller with Ctrl+C; the
job supervisor owns the child process tree and preserves task logs.

Before each model process the controller requires at least2.75 GiB available RAM.
If it is briefly lower after a process exits, it waits up to30 seconds and records
`RESOURCE_WAIT.jsonl`; the threshold, process-tree budget and model budgets are
unchanged. If RAM does not recover, it stops with completed results retained.
Resume current-engine numerical tasks into a new directory with:

```text
python replication/run_public.py --group all --device cpu --resume-from PRIOR_RUN_A PRIOR_RUN_B --out NEW_RUN
```

Resume verifies regenerated input hashes, all20 current model hashes, the frozen
worker, fitting seeds, device and saved per-case acceptance. It rejects duplicate
endpoints and skips only previously accepted tasks. All uncompleted candidates
keep their original budgets. Prior directories remain read-only; new PROGRESS
contains only the newly run tasks. Combine them using `summarize_public.py --runs
PRIOR_RUN_A PRIOR_RUN_B NEW_RUN`. Resumption is for current source and archived R
numerical references; use a separate fresh run for `--with-r`.

The **default CPU profile** runs the simulate_lcmm tutorial, eight small continuous model comparisons, one
N=500 linear comparison and one generated-data candidate grid (K=2,3,4). It is a
representative ordinary-PC path; it does not claim to rerun all R references or all
performance experiments. The **full public profile** runs all eight Table 3 rows,
all five Table 4 rows, and all 30 candidates from the nine Figure 3 datasets. It
uses current source by default; `--engine archived` selects the source snapshots
associated with the historical numerical results.
The default entry explicitly hides CUDA devices from its subprocesses; successful
execution therefore does not rely on the presence of a visible GPU.
`run_full.py --scope sicdb --input LOCAL_FULL.parquet --authorized-sicdb`
replays the declared full hourly chain with the current engine; `--scope device`
routes the historical device protocol (which also performs associated setup and
restricted analyses) and retains its original authorized-input arguments. Both
require separate local data. `--scope figures` rebuilds graphics from aggregate CSVs.
Old GPU seconds are not CPU acceptance thresholds. Scientific values are compared
at the stated tolerances; new wall times and memory measurements are descriptive.

All public fitting inputs are regenerated from the original generators, including
the nine known-class datasets. Base columns are compared to archived inputs at
atol=rtol=1e-12. True labels are removed before fitting and used only for post-fit
evaluation. Archived R numerical outputs are copied separately and identified as
such. By default **no R process runs**. `--with-r --rscript PATH` requests new R
references for the public model comparisons and can substantially increase runtime.
R and lcmm are additional dependencies for that option; pure CPU does not mean
R-independent when rerunning both implementations.

## New public scale benchmark

```text
python replication/make_large_synthetic_data.py --out ../public_scale_input
python replication/run_surrogate.py --manifest ../public_scale_input/MANIFEST.json --device cpu
```

The current independent design has N=6,000, L=240,000, four continuous outcomes,
integer hour times within 0–72, and median 40 rows per subject (observed range12–71).
Lengths are initially discrete-uniform12–73 and randomly adjusted to the fixed total.
It does not match SICdb dimensions or its median follow-up. The earlier size-matched
generator `make_surrogate_data.py` and its aggregate CSVs remain historical materials. The predeclared mechanism
uses four latent classes, class-specific quadratic trajectories, shared Gaussian
random intercepts and marker-specific Gaussian noise. Observed markers are scaled
globally. It uses no clinical records and is not calibrated to SICdb endpoints or
timings. The manifest freezes the seed and input checksum before fitting.

`run_surrogate.py` runs K=1→2→3→4→5 with one initial K=1 fit and 20-start/50-budget
subsequent fits; all completed states and independent score/information checks are
retained. A nonconverged or failed audit stops expansion and is reported rather
than excluded. `--max-k 2` is a small first-step check. This produces **new benchmark
results**, not a replacement or reproduction of the original SICdb Table 7/9.
`run_public_device.py` supplies a separate full-size five-start CPU/GPU comparison:
both runs share the saved K1 result; the GPU run replays the five actual CPU start
vectors, checked element by element. Input preparation and K1 are excluded from
the search timing; start saving/replay I/O is included. It records the one-pair CPU-then-GPU order and independent
state audits. It does not claim three-pair or fixed-kernel coverage.

## R parallel extension

`run_r_parallel.py` runs one configuration at a time using native `lcmm::gridsearch`.
`--mode model --workers 8` changes model `nproc` while leaving starts sequential;
`--mode starts --workers 8` uses gridsearch `cl` with model nproc=1. Do not nest them.
The input must be the protocol's prepared CSV, preserving the original Y response
scale for `lcmm_linear` (not the normalized response used by the beta-link case).
For the two public inputs, `make_r_input.py --case lcmm_linear --generated-dir
PUBLIC_RESULTS` (or `--case mult_linear_linear`) creates it from regenerated base
columns and checks the model columns against the archived input at 1e-12.
For the restricted row use `make_r_input.py --case sicdb_core2 --authorized-sicdb
--sicdb-subset50 LOCAL.csv`; the archived input hash/semantic contract is enforced,
and the frozen scale and Time/72 transformation are applied. Outputs must remain
outside the repository or under ignored `replication_results/`.

```text
python replication/run_r_parallel.py --case lcmm_linear --mode model --workers 8 --input PREPARED.csv --rscript Rscript
python replication/run_r_parallel.py --case lcmm_linear --mode starts --workers 8 --input PREPARED.csv --rscript Rscript
```

Budgets are 50 starts, pilot maxiter=10, final maxiter=100, initial maxiter=100;
the SICdb N=50 case uses five starts. Original per-case seeds are preserved. Native
parallel gridsearch changes RNG streams, so equal start counts do not imply
identical numeric starts. Every pilot's elapsed time and completed fit are saved.
The per-start mean is computed from actual pilot times, not total wall time/rep.
The new R workflow time includes initialization, cluster startup and checkpoint
writes; package loading is outside that scope. New paired speed ratios require a
new corresponding Fast run and endpoint comparison. No historical GPU time is
automatically labeled a new paired measurement.

Resource checks may decline a configuration before launching R. The supervisor
limits process-tree RSS (default 3 GiB), enforces a 1 GiB free-RAM floor, and saves
all completed calls when a job stops. Increasing workers is not presumed faster.
`sicdb_core2` requires `--authorized-sicdb` and a separately authorized local input.
The matching Fast workflow can be run separately with `run_sicdb_pair.py --input
LOCAL_SUBSET50.csv --authorized-sicdb`; it enforces the same input contract and
selects current source by default. Add `--engine archived` to select the historical
engine used by Table9. Its outputs stay
private. This avoids launching unrelated full-cohort tasks for a single paired row.

## Historical bundle coverage (v13 table numbering)

| Current result | Publicly regenerable fitting input? | R requirement / original complete route |
|---|---|---|
| Table 3 | Yes, eight small continuous models | Archived R references by default; `--with-r` reruns R |
| Figure 2 | Yes, N=60 two-marker worked example | `worked_example.py --fit`; K=1–3 comparison and K=2 illustration; no R |
| Table 4 | Yes, five N=500 models | Same distinction; new timing is measured separately |
| Figure 3 | Yes, nine datasets / 30 candidates | No R; full public profile |
| Table 5 | Yes (synthetic nonlinear inputs) | `run_full.py --scope nonlinear`: current release, frozen inputs/budgets and independent audits; archived engine is opt-in |
| Table 6, Supplement S2 | Yes | R/Fast original serial and new parallel protocols; new timing requires both implementations |
| Table 7, Figure 4 | Yes | `run_surrogate.py`; separate generated full-size input |
| Table 8 | Yes | `run_public_device.py`; same actual five starts on CPU and GPU |
| Table 9, Supplement S3 | No | Independent SICdb access; N=50 K=2 serial/parallel protocols |
| Table 10, Figure 5 | No | Independent SICdb access; high-K search and saved-K4 controls |
| Table 11, Figure 6 | No | Authorized full hourly input; current `run_restricted_current.py --mode sicdb`; historical engine remains available |
| Table 12, Figure 7 | No | Authorized full/300-admission inputs; historical device protocol |
| Supplement S1 | Yes | CPU acceptance records, representative default and full public numerical groups |

Figure 1 and capability Table13 describe software structure; their sources are
included with the manuscript. Rendering supplied aggregate CSVs rebuilds published
graphics but is not a rerun of the underlying statistical experiment. Examples:

```text
python replication/run_full.py --scope nonlinear --out ../nonlinear_results
python replication/run_full.py --scope figures
python replication/run_full.py --scope figures --layout legacy
```

The default figure entry reconstructs the v13/v12/v11/v10 displays and consumes public
worked-example exports for Figure2. To recompute the example first, run
`python replication/worked_example.py --fit --out NEW_EXAMPLE_DIRECTORY`, then
`python replication/run_figures.py --example-dir NEW_EXAMPLE_DIRECTORY`.
Use `--layout independent` for the previous v9 figure set.
`--layout structured` selects the previous v7 public input; `--layout legacy`
rebuilds the previous six-figure layout. Old archive plans, frozen filenames and
earlier acceptance JSON retain their original identifiers; the crosswalk resolves
them to the new manuscript. No fitting is performed by either figure command.

For restricted data, obtain SICdb 1.0.8 independently through
[PhysioNet](https://physionet.org/content/sicdb/1.0.8/), satisfy credential/training/
data-use requirements, and use the included independent `sicdb_raw_pipeline`
program. Inputs must pass the archived hash or strict semantic audit contracts;
sample counts alone are insufficient. Read `START_HERE_新设备复现.md` in the archive
for the exact SICdb and device invocations. Restricted inputs and outputs stay
outside a public bundle. An authorized workflow does not imply unrestricted
public reanalysis of those original results.

The latest authorized raw rebuild on 2026-11-22 completed all24 stages in360.692 seconds,
with peak process-tree RSS1210.03 MiB. All three computational inputs (full, N=50 and
N=300) match the frozen ID/time keys and parsed numeric values exactly. File bytes
differ due to serialization. `audit_frozen.py --canonical-only` verifies the
published exact numerical fingerprints without reading the author's frozen
records; matching dimensions alone are insufficient. Public evidence is
`real_validation_20261122.json` and `canonical_validation_20261122.json` in the
standalone preprocessing directory. Earlier evidence is retained. Restricted rows
are excluded.

## Platforms, licenses and interpretation

The original timings used Windows, an i7-14650HX, RTX 5060 Laptop, PyTorch
2.11.0+cu130 and CUDA13.0. Those are recorded performance conditions, not mandatory
hardware for the software. Compatible CPU PyTorch is sufficient for the default
path; CUDA is needed to reproduce GPU execution. Model/result acceptance and
speed claims are reported separately.

FastLCMM retains Apache License2.0, compatible with GPLv3. R lcmm is separately
installed under its own license; its implementation is not copied into FastLCMM.
The archive contains historical implementations solely to reproduce their results;
each task records actual imported source hashes and version, regardless of any
different package metadata already installed in the reader's environment.

## Independent large benchmark update

The current Table7/Figure4 and Table8 source CSVs are `evidence/PUBLIC_SCALE_INDEPENDENT_20261023.csv` and `evidence/PUBLIC_DEVICE_INDEPENDENT_20261023.csv`. Protocol, software versions, independent audits and exact input checksum are in `evidence/PUBLIC_INDEPENDENT_ACCEPTANCE_20261023.json`. The old `SUPPLEMENT_S1_PUBLIC_SCALE.csv` and `SUPPLEMENT_S2_PUBLIC_DEVICE.csv` describe the prior dataset only. Run `python replication/run_large_synthetic_revision.py --out NEW_DIRECTORY` for the complete new GPU scale chain followed by the CPU/GPU pair, or generate with `make_large_synthetic_data.py` and invoke the individual entries above. The complete controller uses CUDA and a3600-second timeout per process; CPU-only users can run the scale entry explicitly with `--device cpu`. Completed outputs and logs remain after failure.


## Windows日志与GPU资源（2026-11-22）

当前监控器使用有界重试处理状态文件的短暂共享锁，并保存一次写入的final_status.json；common.job优先读取最终记录。临时文件与旧记录在永久写入失败时保留。统计模型、收敛阈值和搜索预算未改。实测约1.81 GiB的GPU进程在空闲2.82 GiB时会触及1 GiB系统余量保护，因此GPU大规模/设备任务启动阈值提高为3.25 GiB，建议预留3.5 GiB；CPU阈值仍为2.75 GiB。日志及续跑测试14项、预处理/验收测试17项通过。
