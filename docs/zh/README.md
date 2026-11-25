# FastLCMM 中文文档

本目录说明 `v1.1.1.dev1` 之后的开发快照。拟合模块保留已验证基线，新增多指标观测信息推断模块。请记录实际Git提交号；旧标签保持不变。

建议阅读顺序：

1. [快速开始](01_quickstart.md)：安装、最小示例和常用验证命令。
2. [API 参考](02_api_reference.md)：`hlme()`、`lcmm()`、`multlcmm()` 和后处理入口。
3. [功能与验证层级](03_feature_parity.md)：当前覆盖范围和分层结论字段。
4. [生成数据](04_generated_data.md)：公开验证数据的生成方式。
5. [对标验证协议](05_validation_protocol.md)：单指标、多指标、K-selection 和 thresholds 的运行方式。
6. [项目结构](06_project_structure.md)：仓库目录和提交边界。
7. [R 接口](07_r_interface.md)：通过 `reticulate` 从 R 调用 FastLCMM。
8. [参数化](08_parameterization.md)：模型尺度、约束优化和可复现起点向量变换。

## 当前状态摘要

现版连续结果验证包括13项数值参照、30个模拟候选、12项非线性协议，以及公开规模和同起点设备实验。独立设备复现及16项交付测试均已通过。有序接口的实现与本篇连续结果验证范围分别说明；历史套件保留原协议和来源，不混记为现版新实验。

## 文档范围

中文文档覆盖快速试用、公开 API、验证协议、生成数据、项目结构和 R wrapper。英文入口以根目录 `README.md`、`validation/README.md` 和 `r/README.md` 为主。

## 多指标参数推断

见[标准误与协方差说明](09_multivariate_inference.md)及[独立示例](../../paper/examples/two_marker_example.py)。
