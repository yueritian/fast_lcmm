# Rebuilding the hourly SICdb input

Obtain [SICdb 1.0.8](https://physionet.org/content/sicdb/1.0.8/)
(DOI 10.13026/8m72-6j83) through your own PhysioNet account. Follow the
credentialing and training steps on the project page, accept the
[data use agreement](https://physionet.org/content/sicdb/view-dua/1.0.8/)
and obtain approval for the intended use. Download the original distribution
to a private directory. Keep all records, subsets, logs, posterior
probabilities and fitted models in authorized storage.

## Prepare and check

Run these commands from the root of the tagged checkout. Replace RAW with
the original data directory and RUN and AUDIT.json with fresh absolute paths
outside the checkout. The plan checks headers and resources. The run command
takes the original tables directly and needs no other derived database.

    python -m pip install -r validation/benchmarks/sicdb_raw_pipeline/requirements.txt
    python validation/benchmarks/sicdb_raw_pipeline/pipeline.py plan --raw-dir RAW --out RUN
    python validation/benchmarks/sicdb_raw_pipeline/pipeline.py run --raw-dir RAW --out RUN --authorized-use
    python validation/benchmarks/sicdb_raw_pipeline/audit_frozen.py --canonical-only --candidate-dir RUN --report AUDIT.json

Use the same inputs and add --resume after an interruption. Allow 16 GiB
of workspace and 2 GiB of free disk reserve. The audit checks canonical
numerical fingerprints of all three inputs. Proceed only on exit code zero
with candidate_matches_all_computational_inputs true. The 0-72 hour input
has 6,017 stays, 237,249 rows and four markers. The 50- and 300-stay subsets
use separate draws with seed 20260702, retaining every row of a selected stay.

## Fit

Use the verified paths and new private output directories SMALL and FULL.
The drivers record parameters, convergence diagnostics and elapsed times.

    python replication/run_restricted_current.py --mode small-real --authorized-sicdb --input RUN/reference_subset_n50.csv --audit-report AUDIT.json --out SMALL
    python replication/run_restricted_current.py --mode sicdb --authorized-sicdb --input RUN/fastlcmm_primary_0_72h_min12.parquet --audit-report AUDIT.json --out FULL

For timing comparisons, see replication/run_current_timing.py --help.
Observed times depend on the platform. The public manuscript replication
archive contains the aggregate data for the published plots. Redrawing those
plots requires no access to individual records.

## Repeated workflow timings

The reference posterior is calculated locally. REF and TIMING must be new,
private absolute directories outside the repository. The first command
explicitly starts one serial R reference run. It uses the same audited input,
scaling, five starts, seed 20260703 and native driver as the timing protocol.
This new reference is used for the partition check only. It is separate from
the recorded historical results and from all measured runs.

    python replication/prepare_sicdb_reference.py --authorized-sicdb --input RUN/reference_subset_n50.csv --audit-report AUDIT.json --out REF --run-r
    python replication/run_current_timing.py --prepare --authorized-sicdb --sicdb-input RUN/reference_subset_n50.csv --sicdb-reference REF/native/postprob.csv --out TIMING
    python replication/run_current_timing.py --run --max-round 3 --out TIMING

The last command runs the 45-task matrix including the public inputs. It
requires R with lcmm and a CUDA device. Compare workflow medians only after
checking classifications, convergence and BIC. Keep the reference private.

The older validation drivers under validation/paper1 that use the 300-stay
subset read FASTLCMM_SICDB_INPUT_DIR. If running those drivers, set it to
the private directory containing the audited inputs. They are separate from
the main timing and fitting profiles above.
