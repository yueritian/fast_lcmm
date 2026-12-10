# FastLCMM 1.2.2

[Download source and wheel](https://github.com/yueritian/fast_lcmm/releases/tag/v1.2.2).
The source tag is [v1.2.2](https://github.com/yueritian/fast_lcmm/tree/v1.2.2).

## Installation

Use Python 3.11 for the recorded numerical environment. Install a CPU or CUDA
PyTorch build suitable for the device, then install the release wheel:

```text
python -m pip install fast_lcmm-1.2.2-py3-none-any.whl
```

From the source archive, use `python -m pip install .`. Additional replication
dependencies are listed in `replication/requirements-replication.txt`.

## Models

FastLCMM provides Gaussian single-outcome models, linked latent process models,
and multiple markers sharing a latent process. Model search, posterior
classification and continuous multivariate observed-information inference are
included. Fixed effects use one time variable with contiguous raw powers up
to degree five. See the [capability table](docs/en/03_feature_parity.md).

## Source identity and replication

All 23 Python modules other than the versioned package entry point have the
same bytes as 1.2.1. The entry point differs only in its version assignment.
The [release manifest](replication/RELEASE_SOURCE.json) identifies the current
source, wheel and numerical reference. Prior results retain their actual
source versions and environments.

Start with the [replication guide](replication/README.md). CPU profiles need no
R or CUDA. R reference runs are explicit; SICdb workflows require the
operator's own data authorization. Clinical records are not distributed.
