# Platform, data access and license

FastLCMM runs in Python with PyTorch on CPU or CUDA. Python 3.11 is the tested
replication interpreter. The GPU timing environment used Windows, an RTX 5060
Laptop GPU, PyTorch 2.11.0+cu130 and CUDA 13.0. CPU profiles require no CUDA.

The [replication guide](README.md) separates the CPU default, full public
numerical, performance and authorized SICdb profiles. R reference runs require
R and lcmm. Provided R reference outputs are identified separately from new R
runs. Each run records its actual dependencies and elapsed time.

SICdb records require each operator's own access authorization. Public
materials contain reconstruction programs, synthetic inputs and aggregate
results; clinical records and fitted clinical objects stay local.

FastLCMM is distributed under the [Apache License 2.0](../LICENSE). Apache-2.0 is
[compatible with GPL version 3](https://www.apache.org/licenses/GPL-compatibility.html).

For the recorded CPU paths use Python 3.11, 64-bit arithmetic and the versions
in requirements-public-pinned.txt. Install DuckDB from the independent
[preprocessing requirements](../validation/benchmarks/sicdb_raw_pipeline/requirements.txt)
for authorized SICdb reconstruction. See the [access guide](../validation/benchmarks/sicdb_raw_pipeline/ACCESS.md).
