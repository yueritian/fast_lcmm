# n300 core4 truth-recovery review

Date: 2026-07-10

## Scope

- true K=2, 3, and 4; three generated datasets per K
- n=300 subjects, 12 planned time points, and four continuous markers
- candidate K=2-4 for true K2/K3 and K=2-5 for true K4
- `rep=10`, `maxiter=20`, and `minit_maxiter=30`
- CUDA, float64, explicit seed, and default `random_minit` from `B`

Generated class labels were removed before every fit. Metrics were calculated
only after fitting by joining the saved subject classifications to truth by
subject ID. Aligned accuracy was reported only when fitted K equaled true K.

The machine-readable source is:

- `validation/reports/simulation_truth_recovery/clean_n300_core4_multiseed_summary.csv`

## Results

| True K | Datasets | BIC selected true K | Converged selected models | Selected-model ARI | Selected-model aligned accuracy |
|---:|---:|---:|---:|---:|---:|
| 2 | 3 | 3/3 | 3/3 | 1.000 in all datasets | 1.000 in all datasets |
| 3 | 3 | 3/3 | 3/3 | 1.000 in all datasets | 1.000 in all datasets |
| 4 | 3 | 3/3 | 3/3 | 1.000 in all datasets | 1.000 in all datasets |

In the true-K4 datasets, K5 candidates did not improve BIC over K4. The result
therefore supports both class recovery and candidate-K selection under this
controlled, identifiable data-generating mechanism.

## Interpretation boundary

This experiment verifies hidden-label recovery under the specified clean
simulation. It does not establish universal BIC consistency, robustness to all
forms of continuous clinical heterogeneity, parameter bias or interval
coverage, or clinical validity. Additional factorial simulations are not part
of the current paper unless required by the target journal.
