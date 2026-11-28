# SE interface revision checks 2026-11-28

The aggregate receipts cover 52 focused tests, ten deterministic saved-model
regressions, spline/beta whole-versus-chunked information checks, and five
CLI/example contracts. Nine saved results are `ok`; the weak beta example is
`ok_weak_information`. Parameters, Hessians and covariance arrays are bitwise
identical to the previous module on the same device. No model optimization or
R process was started. This is author-device validation, not independent-device
SE acceptance or a coverage simulation.

The same 52 tests also pass from an isolated wheel installation. Installed
module bytes match the source; numerical dependencies are shared with the
author environment. This is packaging validation, not a second device.

The prior module is preserved by Git commit
`d23cc0625cab58a65c8a2cf651590742ecd40626` and SHA256
`d65a8880ef8b0f7e6df4d7cf77fd2374ee0c6e3edb4fcf2b70ef0e0247f4381e`.
The current module hash is in `FINAL_AUDIT.json` and
`../../DEVELOPMENT_SOURCE.json`.

The two source copies record the exact author-check orchestration, including
its author-local saved-state layout. They are provenance, not portable public
entry points. General saved-state checks use
`replication/inference/check_saved_inference.py` with explicit input/model paths;
portable unit checks use `tests/test_inference_mult.py` and
`tests/test_public_api.py`.

All original logs, including an initial mistaken overflow assertion in a new
test, are retained locally. The corrected test verifies the actual finite
bound; an additional case tests genuine overflow. No production numerical
formula was changed to satisfy that assertion. Expected CLI rejections of weak
information have exit code 1 and are recorded as successful access-protection
contracts, not numerical failures.

This directory contains aggregate checks and source, not fitted objects,
individual-level measurements or posteriors. The manuscript receipt is a
content/layout audit, not an experiment result.
