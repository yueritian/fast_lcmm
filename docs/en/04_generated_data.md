# Generated data

Public experiments use synthetic longitudinal data with fixed seeds, class
structures, measurement schedules and noise settings. They can run without
SICdb access.

## Paper inputs

Regenerate numerical-reference and class-recovery inputs:

```text
python replication/run_public.py --generate-only --out replication_results/public_inputs
```

Generate the independent four-marker scale input:

```text
python replication/make_large_synthetic_data.py --out replication_results/scale_input
```

The latter contains 6,000 units and 240,000 rows. Use its generated
`MANIFEST.json` for the corresponding fitting protocol. Commands and input
checks are described in the [replication guide](../../replication/README.md).

## Additional simulations

```text
python validation/benchmarks/generated_data/generate_data.py --subjects 100 --timepoints 24 --classes 4 --seed 20260712
```

This generator supports K=2–5. Suite-specific generators are listed under
[validation](../../validation/README.md).

## Stored data

The reference archive retains public synthetic inputs and reference outputs;
`replication/evidence/` stores aggregate results and checksums. New outputs
are generated locally and ignored by Git. Clinical records, clinical
posteriors and clinical fitted states are excluded from public distribution.

Each experiment records input hashes, random seeds, model settings, actual
source, software versions, device, optimization budgets and timing scope.
