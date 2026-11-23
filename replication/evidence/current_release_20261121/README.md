# Current-release public verification, 2026-11-21

All13 public model comparisons and30 simulation candidates were newly fitted using the current1.1.1.dev1 source, CPU, one thread and hidden CUDA. R endpoints are archived numerical references; R was not rerun and no new paired R speed ratio is asserted. All43 tasks passed. All9 full candidate grids selected the generating K and ARI=1.

New tables are separate from historical manuscript tables. TABLE3_NEW and TABLE4_NEW contain newly measured Fast CPU times only. Their R times and speed ratios were explicitly removed. The current source hashes, run provenance, total score and BIC checks are recorded separately. The two resource pauses occurred before the next fit;26 accepted results were validated and retained, followed by17 new tasks. No candidate was duplicated or chosen among reruns.

## Additional current-release verification, 2026-11-22

PUBLIC_SCALE_CURRENT_20261122: all five public GPU scale candidates passed, selected K=4, 2033.246 seconds total fitting. DEVICE_PAIRED_CURRENT_20261122: a fresh same-session CPU/GPU pair,126.453/65.129 seconds, ratio1.94158, ARI1. Earlier interrupted device attempts are retained separately and are not used in that ratio.

SICDB_SMALL_CURRENT_20261122: all21 current-source endpoints passed, historical BIC difference0. SICDB_FULL_CURRENT_20261122: all6 endpoints passed, maximum absolute historical BIC difference5.59e-9. Its K1→modeK2→K3→K4→K5 chain took1489.368 seconds; the extra single-branch K2 control is not included in that chain time. These files contain aggregate summaries only, not patient rows, posteriors or fitted clinical states. Independent data authorization remains necessary to rerun the restricted experiments.

The separate12 nonlinear protocols retain their earlier current-source and second-device evidence; they were not newly repeated in this43-task profile.
