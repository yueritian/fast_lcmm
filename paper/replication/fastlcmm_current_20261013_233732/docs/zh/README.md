# FastLCMM 中文文档

本目录是 FastLCMM 1.1 的中文主文档。FastLCMM 面向大规模纵向医学轨迹建模，提供基于 PyTorch 的 latent class mixed model / latent process mixed model 实现，并使用 R `lcmm` 作为主要参考实现进行公开验证。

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

非 thresholds 的单指标和多指标主线支持 FastLCMM 1.1 的主要验证结论。单指标 `lcmm_thresholds` 已具备正式规模验证结果；多指标 `mult_linear_thresholds` 作为 targeted/supplementary validation 管理。

方法论文验证层进一步包含 true-K K2-K5 模型族检查、四指标隐藏标签真值恢复、
core2 R-like/free 优化对标，以及 6017 例 full core4 可行性分析。

`mult_linear_beta` 的结果按分类一致性、likelihood/link 公式一致性和优化状态分别解释。验证报告使用 `model_parity`、`classification_parity`、`likelihood_agreement`、`optimization_status` 和 `runtime_status` 等分层字段。

## 文档范围

中文文档覆盖快速试用、公开 API、验证协议、生成数据、项目结构和 R wrapper。英文入口以根目录 `README.md`、`validation/README.md` 和 `r/README.md` 为主。
