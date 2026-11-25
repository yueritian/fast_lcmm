# 03 功能与验证层级

本页描述 FastLCMM 与 R `lcmm` reference 的功能范围和验证层级。验证重点包括模型设定、分类结果、拟合统计量、优化状态和运行时间。

## 状态定义

| 状态 | 含义 |
|---|---|
| 已实现 | 当前代码具备对应功能，并有测试或 validation 入口 |
| 部分实现 | API 或核心路径存在，仍需补充 R 对照或边界条件验证 |
| 未实现 | 当前代码没有该功能，不纳入文档声明范围 |

## 主模型范围

| R `lcmm` 功能 | FastLCMM 状态 | FastLCMM 入口 | 验证层级 |
|---|---|---|---|
| `hlme` Gaussian 单指标 | 已实现 | `hlme()` | model/classification/likelihood/runtime |
| `hlme` random intercept | 已实现 | `random="~ 1"` | model/classification/likelihood/runtime |
| `hlme` random slope | 已实现 | `random="~ Time"` | model/classification/likelihood/runtime |
| `hlme` classmb | 已实现 | `classmb="~ X1 + X2"` | model/classification/likelihood/runtime |
| `lcmm` linear link | 已实现 | `lcmm(link="linear")` | model/classification/likelihood/runtime |
| `lcmm` beta link | 已实现 | R-style beta 参数化和稳定 beta CDF 数值积分 | model/classification/likelihood/runtime |
| `lcmm` splines link | 已实现 | `lcmm(link="splines", intnodes=5)` | model/classification/likelihood/runtime |
| `lcmm` thresholds link | 已实现 | 有序分类 link；计算较重 | model/classification/likelihood/runtime 或 专项验证 |
| `multlcmm` continuous Gaussian common latent process | 已实现 | 多连续指标 common latent process | model/classification/likelihood/runtime |
| `multlcmm` beta link | 已实现 | 连续 + beta link | classification parity + likelihood-formula agreement + optimization status |
| `multlcmm` splines link | 已实现 | continuous + nonlinear marker link | model/classification/likelihood/runtime |
| `multlcmm` thresholds link | 已实现 | continuous + ordinal marker link | targeted/supplementary validation |
| `Jointlcmm` | 未实现 | 纵向-生存联合模型 | 不纳入文档声明范围 |
| `mpjlcmm` | 未实现 | joint latent class framework | 不纳入文档声明范围 |

## 后处理与统计工具

| 功能 | FastLCMM 状态 | 说明 |
|---|---|---|
| posterior class probability | 已实现 | `postprob()` / result `.pprob` |
| class assignment | 已实现 | result `.assigned_class` |
| ARI | 已实现 | `adjusted_rand_index()` |
| label-aligned classification agreement | 已实现 | validation helper |
| BIC / AIC / loglik | 已实现 | result attributes |
| trajectory prediction | 已实现 | `predict_y()` |
| trajectory plotting | 已实现 | `plot_trajectories()` |
| repeated-start loglik plotting | 已实现 | `plot_rep_logliks()` |
| EPOCE / Diffepoce | 已实现 | helper API；作为主结论使用时需结合对应验证范围 |
| Wald test | 已实现 | helper API；作为主结论使用时需结合对应验证范围 |
| externVar / VarExpl | 部分实现 | API 存在，需要与 R 结果继续复核 |

## 验证结论字段

正式结果表使用分层字段描述不同证据来源：

| 字段 | 含义 |
|---|---|
| `model_parity` | 是否为同一统计模型框架 |
| `classification_parity` | R-vs-FastLCMM ARI 和 label-aligned rate |
| `likelihood_agreement` | loglik/BIC 差异及其解释 |
| `optimization_status` | 收敛代码、局部最优、起点敏感性 |
| `runtime_status` | R time、FastLCMM time、speedup |

非 thresholds 主验证与 K-selection 主结论支持 FastLCMM 的 1.1 定位。高 K 候选和 nonlinear beta 多指标 case 用于呈现 BIC 惩罚、局部最优和分类稳定性。

## `mult_linear_beta` 优化策略

`mult_linear_beta` 属于 nonlinear beta link + K-class mixture + common latent process 的非凸优化 case。FastLCMM validation runner 使用并记录与其他支持 link 相同的可审计多起点路径：

| 字段 | 含义 |
|---|---|
| `optimizer_strategy` | 实际使用的优化器策略，例如 `staged` |
| `start_strategy` | repeated-start 起点序列，例如 `trajectory_kmeans,residual_quantile,time_slope,link_mean,random_minit` |
| `optimization_notes.effective_start_maxiter` | repeated-start 实际迭代预算，与请求的 `maxiter` 一致 |
| `rep_loglik_trace.csv` | 每个起点的 loglik、收敛状态、class proportion 和 selectable 状态 |

当分类一致、R 参数代入 FastLCMM likelihood 接近，但 Fast/R 任一侧存在 `conv=2` 或相邻局部最优时，结果会归入 optimization-status review，而不是归入公式层面的差异。

## thresholds 状态

`lcmm_thresholds` 和 `mult_linear_thresholds` 已实现。thresholds link 涉及离散概率和积分路径，计算量高于 linear、beta 和 splines，因此验证按模型复杂度分层呈现：

- 单指标 `lcmm_thresholds`：已有 `n=500, timepoints=24, K=2, rep=50, maxiter=10, r-workers=4` 的正式规模证据；
- 多指标 `mult_linear_thresholds`：作为 thresholds-special、targeted 或 supplementary validation 报告；
- dedicated long run：需要在运行记录中注明样本量、`rep`、`maxiter`、`gh_nodes`、`r_thresholds_nmc`、R workers 和 timeout。

## `lcmm_thresholds` rep=50 结果

单指标 `lcmm_thresholds` 已完成 `n=500, timepoints=24, K=2, rep=50, maxiter=10, r-workers=4` 的 R-vs-FastLCMM 验证。结果：

| 指标 | FastLCMM | R `lcmm` |
|---|---:|---:|
| loglik | `-13883.182617` | `-13883.141128` |
| BIC | `27828.511315` | `27828.428338` |
| conv | `1` | `1` |
| runtime | `62.03 s` | `780.53 s` |
| speedup | `12.58x` |  |
| R-vs-Fast ARI/aligned | `1.0 / 1.0` |  |
| BIC diff Fast-R | `0.082977` |  |

分层结论：`model_parity=same_model_family`、`classification_parity=classification_parity`、`likelihood_agreement=likelihood_agreement`、`optimization_status=converged`、`runtime_status=faster_than_R`。

## `mult_linear_thresholds` 验证范围

`mult_linear_thresholds` 是多指标 common latent process + thresholds link。由于 R `multlcmm` thresholds reference 的积分和 gridsearch 耗时较高，该 case 作为 targeted/supplementary validation 呈现。需要补充证据时，可优先使用 `n=20, rep=5, maxiter=50, r_thresholds_nmc=100` 等有明确边界的 targeted 配置，再扩展到更大规模运行。



## 开发快照的多指标参数不确定性

`fast_lcmm.inference_mult.infer` 对共同随机截距、K≥1、M≥2、linear/beta/I-spline连续链接提供完整观测信息协方差及模型型SE。有序及随机斜率SE尚未支持。上表描述实现能力，不表示全部选项均已完成独立跨软件验证。见[验证范围与数值状态](09_multivariate_inference.md)。
