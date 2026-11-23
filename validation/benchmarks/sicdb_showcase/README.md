# SICDB ICU-scale benchmark assets

This directory contains the fitting configuration and benchmark scripts for an
ICU-scale four-marker FastLCMM example. Patient-level clinical data are not
stored in Git.

Tracked scope:

- `scripts/run_fast_reference.py`
- `scripts/run_fastlcmm_grid.py`
- `scripts/run_r_lcmm_reference.R`
- `scripts/compare_reference_results.py`
- `config/model_grid.json`

Local outputs belong under ignored `validation/reports/sicdb_showcase/`. The
full core4 protocol used CUDA, float64, seed 20260703, `rep=20`, `maxiter=50`,
and one-class `minit_maxiter=80` followed by the diversified default start
cycle.

Clinical phenotype naming, trajectory interpretation, and outcome-model scripts
belong to the separate SICDB-derived clinical analysis and are not part of this
software benchmark directory.
