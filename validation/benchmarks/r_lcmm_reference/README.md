# R lcmm reference validation

R `lcmm`/`hlme` provides the statistical reference implementation.
The K2 generated-data suite is the cross-engine numerical anchor. FastLCMM
R-inspired runs provide an `ng=1` model through `B` and use
`lcmm_gridsearch_like`; free runs use `B` with `random_minit`.

The K2-K5 core2 comparison records the endpoints reached by R-inspired and
free searches. Known-class simulations assess class recovery and K selection.

The core4 n=50 reference records an R initialization that did not converge
under the specified budget. Its status and timing are kept with that protocol.

Use `scripts/compare_fast_to_r_reference.py` to compute ARI, aligned agreement,
BIC differences, and runtime ratios from FastLCMM and R outputs produced from
the same data and protocol.
