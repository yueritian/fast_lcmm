# Threshold-link bounded validation review

Date: 2026-07-10

## Scope

- n=40 subjects and eight planned time points
- true K matched fitted K
- `lcmm_thresholds`: `rep=1`, `maxiter=30` uniformly for K2-K5; an earlier
  `maxiter=5` K3 run is retained only as an iteration-budget diagnostic
- `mult_linear_thresholds`: `rep=1`, `maxiter=5`, five integration points,
  float64, explicit seed

Truth labels were removed before fitting and joined back by subject ID after
fitting. The machine summary is stored locally under:

- `validation/reports/full_model_matrix/threshold_true_k_bounded/matrix_summary.csv`
- `validation/reports/full_model_matrix/threshold_true_k_bounded/matrix_summary.md`

## Findings

The multivariate thresholds path completed with `conv=1` at K2-K5. Runtime
rose from 53.7 seconds at K2 to 383.7 seconds at K5 despite the bounded
`rep=1`, `maxiter=5` protocol. Classification recovery was exact at K2 but
weaker at K3-K5; K5 ARI was 0.146 with aligned accuracy 0.425.

The single-marker thresholds path completed with `conv=1` at K2-K5
under the uniform `maxiter=30` protocol. An earlier K3 `maxiter=5` diagnostic
returned `conv=2`; increasing the common iteration budget changed convergence
status but left likelihood, BIC, and classification essentially unchanged.
K5 required 17.4 seconds but recovered the generated classes poorly
(ARI 0.192, aligned accuracy 0.550).

## Decision

All requested K2-K5 threshold entry points have now been exercised. Do not
increase repeats or iteration budgets until an easy ordinal DGP and posterior
diagnostic distinguish information loss from an implementation problem. For
the paper, thresholds remain bounded supplementary functionality evidence,
not truth-recovery evidence. The primary correctness and scalability claims
remain centered on the Gaussian continuous LCMM/HLME scope.
