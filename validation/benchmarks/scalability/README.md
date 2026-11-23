# Scalability validation

FastLCMM is evaluated against likelihood-based R `lcmm`/`hlme` workflows and
against increasing n, marker count, K, and repeated starts. Longitudinal
k-means and distance-clustering packages are not equivalent statistical
comparators.

Retained evidence includes:

1. generated-data K2 R/FastLCMM validation across model families;
2. core2 R, FastLCMM R-like, and FastLCMM free K2-K5 comparison;
3. core2 n50/n100/n300 runs and K4/K5 multi-seed stability;
4. full core4 K2-K5 fitting for 6017 subjects and 237249 rows.

Every report must record n, rows, markers, K, repeated starts, max iterations,
device, dtype, seed, start strategy, runtime, convergence, BIC/logLik, class
counts, and posterior certainty. Threshold scalability remains bounded and
supplementary.
