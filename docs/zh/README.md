# FastLCMM 中文文档

FastLCMM 1.2.1 提供模型拟合、分类和多指标观测信息推断。论文源码固定为
[v1.2.1](https://github.com/yueritian/fast_lcmm/tree/v1.2.1)。

1. [快速开始](01_quickstart.md)：安装、CPU 示例与检查。
2. [API 参考](02_api_reference.md)：模型、参数和拟合后分析。
3. [功能范围](03_feature_parity.md)：模型能力和验证结果字段。
4. [生成数据](04_generated_data.md)：公开输入和生成方法。
5. [验证协议](05_validation_protocol.md)：R 对照及实验设置。
6. [项目结构](06_project_structure.md)：源码、测试和复现材料。
7. [R 接口](07_r_interface.md)：通过 reticulate 调用 FastLCMM。
8. [参数化](08_parameterization.md)：模型尺度及起点向量变换。
9. [多指标推断](09_multivariate_inference.md)：标准误、协方差和数值状态。

论文实验见[复现说明](../../replication/README.md)。
[双指标示例](../../paper/examples/two_marker_example.py)可生成输入，完成拟合并计算 SE。
