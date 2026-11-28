# Project structure

| Path | Contents |
|---|---|
| `src/fast_lcmm/` | Model likelihoods, fitting, search, result objects and inference |
| `docs/en/`, `docs/zh/` | User documentation |
| `r/` | Optional reticulate interface |
| `tests/` | API, numerical, optimizer, logging and recovery tests |
| `replication/` | Paper protocols, public generators and release checks |
| `replication/evidence/` | Aggregate numerical results and provenance |
| `replication/RELEASE_SOURCE.json` | Current source and wheel checksums |
| `validation/benchmarks/` | Additional R comparison and simulation suites |
| `paper/examples/` | Standalone examples |
| `paper/figures/`, `paper/tables/` | Selected figure and aggregate table sources |
| `paper/replication/fastlcmm_current_20261013_233732/` | Historical public reference archive |

## Core modules

| Module | Role |
|---|---|
| `_fit.py` | Gaussian `hlme` fitting |
| `_lcmm.py`, `_link.py` | Single-outcome latent process models and links |
| `_multlcmm.py` | Multivariate models and multi-start fitting |
| `_selection.py`, `_modes.py` | Model search and retained local solutions |
| `_result.py`, `_state.py` | Results and saved state |
| `_postfit.py` | Predictions, plots and other post-fit tools |
| `inference_mult.py` | Multivariate observed-information inference |
| `api.py`, `__init__.py` | Public exports |

New experiment outputs go under the ignored `replication_results/` or
`validation/reports/` directories. Clinical inputs and fitted clinical states
remain in authorized local storage. Internal manuscript drafts and editing
utilities are kept outside the tracked software.
