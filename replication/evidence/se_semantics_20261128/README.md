# Inference interface checks — 2026-11-28

The receipts cover interface contracts, ten saved-model comparisons and
spline/beta whole-versus-chunked information. Nine saved results are `ok`;
one beta result is `ok_weak_information`. Numerical arrays and model states
are checked against the identified reference source.

`FINAL_AUDIT.json` records the results. `MANIFEST.json` identifies the
distributed evidence. Source copies in this directory describe the recorded
author-device setup. General saved-state checking uses
`replication/inference/check_saved_inference.py` with explicit model/input paths.

The checks include aggregate statistics and program sources, without clinical
records or fitted clinical objects.
