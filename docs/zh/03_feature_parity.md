# 03 功能与验证层级

本页描述 FastLCMM 与 R `lcmm` reference 的功能范围和验证层级。验证重点包括模型设定、分类结果、拟合统计量、优化状态和运行时间。

## 状态定义

| 状态 | 含义 |
|---|---|
| 已实现 | 当前代码具备对应功能，并有测试或 validation 入口 |
| 部分实现 | API 或核心路径存在，仍需补充 R 对照或边界条件验证 |
| 未实现 | 当前代码没有该功能，不纳入 1.0 主结论 |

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
| `Jointlcmm` | 未实现 | 纵向-生存联合模型 | 不纳入 1.0 |
| `mpjlcmm` | 未实现 | joint latent class framework | 不纳入 1.0 |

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

非 thresholds 主验证与 K-selection 主结论支持 FastLCMM 的 1.0 定位。高 K 候选和 nonlinear beta 多指标 case 用于呈现 BIC 惩罚、局部最优和分类稳定性。

## `mult_linear_beta` 优化策略

`mult_linear_beta` 属于 nonlinear beta link + K-class mixture + common latent process 的非凸优化 case。FastLCMM validation runner 会记录固定、可审计的优化路径：

| 字段 | 含义 |
|---|---|
| `optimizer_strategy` | 实际使用的优化器策略，例如 `staged` |
| `start_strategy` | repeated-start 起点序列，例如 `trajectory_kmeans,residual_quantile,time_slope,link_mean,link_mean` |
| `optimization_notes.beta_anchor_active` | `maxiter > 10` 时是否启用 beta K-class anchor |
| `optimization_notes.effective_start_maxiter` | K-class repeated-start 阶段实际使用的迭代预算；beta anchor 情况下为 `10` |
| `optimization_notes.beta_refinement_active` | 是否进入 hard-class、beta-link shape 和 latent-scale refinement |
| `rep_loglik_trace.csv` | 每个起点和 refinement 的 loglik、收敛状态、class proportion 和 selectable 状态 |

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
| loglik | `-13883.181641` | `-13883.141128` |
| BIC | `27828.509362` | `27828.428338` |
| conv | `1` | `1` |
| runtime | `83.83 s` | `780.53 s` |
| speedup | `9.31x` |  |
| R-vs-Fast ARI/aligned | `1.0 / 1.0` |  |
| BIC diff Fast-R | `0.081024` |  |

分层结论：`model_parity=same_model_family`、`classification_parity=classification_parity`、`likelihood_agreement=likelihood_agreement`、`optimization_status=converged`、`runtime_status=faster_than_R`。

## `mult_linear_thresholds` 验证范围

`mult_linear_thresholds` 是多指标 common latent process + thresholds link。由于 R `multlcmm` thresholds reference 的积分和 gridsearch 耗时较高，该 case 在 1.0 文档中作为 targeted/supplementary validation 呈现。需要补充证据时，可优先使用 `n=20, rep=5, maxiter=50, r_thresholds_nmc=100` 等有明确边界的 targeted 配置，再扩展到更大规模运行。


