# Paper replication assets

The software accompanying the paper is FastLCMM [v1.2.3](https://github.com/yueritian/fast_lcmm/tree/v1.2.3),
including model fitting and multivariate inference. Start with the
[replication guide](../replication/README.md).

| Material | Location |
|---|---|
| Standalone fitting and SE example | [examples/two_marker_example.py](examples/two_marker_example.py) |
| Public numerical and scale protocols | [../replication/](../replication/) |
| Aggregate results and run identifiers | [../replication/evidence/](../replication/evidence/) |
| Figure sources | `figures/`, `tables/`, selected programs under `scripts/` |
| Historical synthetic inputs, reference outputs and drivers | [reference archive](replication/fastlcmm_current_20261013_233732/) |

Archived experiments retain their original versions and checksums. Figure
reconstruction uses aggregate outputs; model reproduction runs the corresponding
fitting protocol. Clinical records and fitted clinical objects require the
operator's own SICdb authorization and remain local.
