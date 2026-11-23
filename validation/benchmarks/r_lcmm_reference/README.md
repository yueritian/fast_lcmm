# R lcmm reference validation

R `lcmm`/`hlme` provides the statistical reference implementation.
The K2 generated-data suite is the cross-engine numerical anchor. FastLCMM
R-inspired runs provide an `ng=1` model through `B` and use
`lcmm_gridsearch_like`; free runs use `B` with `random_minit`.

The paper does not require independent optimizers to reproduce the same local
basin at every higher K. Higher-K correctness is assessed against simulation
truth, while the core2 K2-K5 comparison characterizes R-like and free
optimization behavior.

No additional large R grid is planned. The R core4 n=50 minit boundary is
reported as a protocol-specific non-convergence result, not as a claim that R
cannot fit multivariate LCMMs.

Use `scripts/compare_fast_to_r_reference.py` to compute ARI, aligned agreement,
BIC differences, and runtime ratios from FastLCMM and R outputs produced from
the same data and protocol.
