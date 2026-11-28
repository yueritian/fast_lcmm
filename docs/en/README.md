# FastLCMM documentation

FastLCMM 1.2.0 provides model fitting, classification and multivariate
observed-information inference. The paper source is fixed at
[v1.2.0](https://github.com/yueritian/fast_lcmm/tree/v1.2.0).

1. [Quick start](01_quickstart.md): installation, a CPU example and checks.
2. [API reference](02_api_reference.md): models, arguments and post-fit tools.
3. [Supported features](03_feature_parity.md): model capabilities and validation fields.
4. [Generated data](04_generated_data.md): public inputs and data generation.
5. [Validation protocols](05_validation_protocol.md): R comparisons and experiment settings.
6. [Project structure](06_project_structure.md): source, tests and replication materials.
7. [R interface](07_r_interface.md): calling FastLCMM through reticulate.
8. [Parameterization](08_parameterization.md): model scale and start-vector transformations.
9. [Multivariate inference](../multivariate_inference.md): SE, covariance and numerical status.

For the paper experiments, use the [replication guide](../../replication/README.md).
The [standalone example](../../paper/examples/two_marker_example.py) generates
input and runs fitting and SE together.
