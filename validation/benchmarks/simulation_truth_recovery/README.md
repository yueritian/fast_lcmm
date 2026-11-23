# Simulation truth-recovery validation

This suite generates known latent classes, removes truth labels before fitting,
and evaluates FastLCMM against simulation truth. It is separate from the R
`lcmm` comparison suite.

## Leakage boundary

`generated_class` and `true_class` are evaluation metadata. Fitting scripts
must drop them before calling FastLCMM. Metrics are recomputed after fitting by
joining labels to saved class outputs by subject ID.

## Retained primary experiment

- true K: 2, 3, and 4
- n=300, 12 planned time points, four continuous markers
- clean moderate-separation DGP, three seeds per true K
- `rep=10`, `maxiter=20`, one-class `minit_maxiter=30`
- CUDA, float64, explicit seed, default `random_minit` with `B`

BIC selected true K and the selected model achieved ARI=1.000 in all nine
retained datasets. See `truth_recovery_review.md` for the evidence boundary.

Do not expand to large factorial grids, n=6000 simulation, or CPU/GPU crossed
experiments unless a target journal specifically requires them.
