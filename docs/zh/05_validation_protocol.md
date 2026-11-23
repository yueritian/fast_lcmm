# 05 对标验证协议

验证目标是让开发者、审稿人和社区用户能够复现同一套 R `lcmm` 与 FastLCMM 对比流程，并明确区分模型框架、分类结果、BIC/loglik、优化状态和运行时间。

## 统一入口

```powershell
python validation/run_validation.py --help
```

核心参数：

| 参数 | 含义 |
|---|---|
| `--suite` | `single`, `multi`, `scale`, `difficulty`, `k-selection`, `thresholds-special` |
| `--subjects` | 受试者数量，例如 `500` 或 `500,1000,2000` |
| `--timepoints` | 时间点数量，主实验为 `24` |
| `--ng` | 潜在类别数 K |
| `--rep` | 多起点重复次数 |
| `--maxiter` | 每个起点最大迭代次数 |
| `--r-workers` | R gridsearch workers |
| `--gh-nodes` | FastLCMM Gauss-Hermite 或 QMC 积分节点数 |
| `--r-thresholds-nmc` | R `multlcmm(link="thresholds")` Monte Carlo 积分点数 |
| `--allow-long-thresholds-r` | 显式允许运行耗时 R thresholds |
| `--timeout-sec` | 单个 R 或 Python 子进程超时时间 |

## 测试用机

| 项目 | 配置 |
|---|---|
| CPU | Intel Core i7-7700 |
| 内存 | 32 GB |
| 硬盘 | NVMe SSD |
| GPU | MSI GeForce RTX 3060 12 GB |
| R workers | 4 |

## 单指标常规方法

```powershell
python validation/run_validation.py --suite single --subjects 500 --timepoints 24 --ng 2 --rep 50 --maxiter 10 --r-workers 4
```

该命令运行 6 个非 thresholds 方法：

| method | R 模型 | FastLCMM 模型 |
|---|---|---|
| `hlme_random_intercept` | `hlme(random=~1)` | `hlme(random="~ 1")` |
| `hlme_random_slope` | `hlme(random=~Time)` | `hlme(random="~ Time")` |
| `hlme_classmb` | `hlme(classmb=~X1+X2)` | `hlme(classmb="~ X1 + X2")` |
| `lcmm_linear` | `lcmm(link="linear")` | `lcmm(link="linear")` |
| `lcmm_beta` | `lcmm(link="beta")` | `lcmm(link="beta")` |
| `lcmm_splines` | `lcmm(link="5-quant-splines")` | `lcmm(link="splines")` |

单指标 thresholds 可单独启动：

```powershell
python validation/run_validation.py --suite single --single-methods lcmm_thresholds --subjects 500 --timepoints 24 --ng 2 --rep 50 --maxiter 10 --r-workers 4 --timeout-sec 7200
```

## 多指标常规方法

```powershell
python validation/run_validation.py --suite multi --subjects 500 --timepoints 24 --ng 2 --rep 50 --maxiter 10 --r-workers 4
```

该命令运行 3 个非 thresholds 方法，并列出单独运行的 thresholds 专项方法：

| method | R 模型 | 说明 |
|---|---|---|
| `mult_linear_linear` | `multlcmm(link=c("linear","linear"))` | 多连续指标 common latent process |
| `mult_linear_beta` | `multlcmm(link=c("linear","beta"))` | 连续 + beta link；分类、似然和优化状态分层解释 |
| `mult_linear_splines` | `multlcmm(link=c("linear","5-quant-splines"))` | 连续 + splines link |
| `mult_linear_thresholds` | `multlcmm(link=c("linear","thresholds"))` | 连续 + 有序分类 link；通过 thresholds-special 或有界小样本验证呈现 |

多指标 FastLCMM runner 会记录：

- `--optimizer-strategy staged`
- `--start-strategies trajectory_kmeans,residual_quantile,time_slope,link_mean,random_minit`
- `rep_loglik_trace.csv`：每个起点的初始 loglik、分阶段 loglik、最终 loglik、类别比例和可选状态

## K-selection

```powershell
python validation/run_validation.py --suite k-selection --k-values 1,2,3,4 --k-methods hlme_random_intercept,lcmm_beta,mult_linear_linear,mult_linear_beta --timepoints 24 --maxiter 10 --r-workers 4
```

K-selection 验证结果显示，FastLCMM 与 R `lcmm` 在四个方法上均根据最小 BIC 选择 `K=2`：

| 方法 | Fast 选 K | R 选 K |
|---|---:|---:|
| `hlme_random_intercept` | 2 | 2 |
| `lcmm_beta` | 2 | 2 |
| `mult_linear_linear` | 2 | 2 |
| `mult_linear_beta` | 2 | 2 |

K=3/4 候选用于观察 BIC 惩罚、局部最优和分类稳定性；K=2 是该组验证的主报告结果。

## thresholds-special

`thresholds` 模型在 R 侧和 FastLCMM 侧都涉及更重的积分计算。验证按规模和目的拆分为 smoke、medium targeted check 和 dedicated long run。

Smoke 检查：

```powershell
python validation/run_validation.py --suite thresholds-special --thresholds-subjects 10 --timepoints 24 --ng 2 --rep 1 --maxiter 10 --r-workers 4 --gh-nodes 100 --r-thresholds-nmc 100 --allow-long-thresholds-r --timeout-sec 600
```

中等规模专项检查：

```powershell
python validation/run_validation.py --suite thresholds-special --thresholds-subjects 20 --timepoints 24 --ng 2 --rep 1 --maxiter 50 --r-workers 4 --gh-nodes 100 --r-thresholds-nmc 100 --allow-long-thresholds-r --timeout-sec 7200
```

专项长时运行 需要记录样本量、`rep`、`maxiter`、`gh_nodes`、`r_thresholds_nmc`、R workers 和 timeout。当两侧积分精度或初始化策略不同，分类一致性、BIC/loglik 和优化状态分别解释。

## 输出文件

每个 method 输出目录包含原始结果和分层摘要：

| 文件 | 含义 |
|---|---|
| `r_summary.csv` | R `lcmm` 原始摘要；保留 R 端运行状态 |
| `comparison_summary.csv` | R 与 FastLCMM 的原始合并指标 |
| `validation_summary.csv` | 分层解释主表 |
| `classification_summary.csv` | generated 和 R-vs-FastLCMM 分类指标 |
| `fit_statistics_summary.csv` | loglik、BIC、conv 和 likelihood diagnostic |
| `runtime_summary.csv` | R time、FastLCMM time、speedup |
| `rep_loglik_trace.csv` | Fast repeated-start loglik 分布，用于诊断局部最优 |
| `*_postprob.csv` | R 和 FastLCMM posterior probability |
| `*_classification_compare.csv` | subject-level 分类对照 |

## 汇总脚本

生成紧凑结果表：

```powershell
python validation/collect_validation_summaries.py validation/reports/benchmarks --out validation/reports/benchmarks/compact_summary.csv
```

该脚本递归读取 `comparison_summary.csv` 和 `validation_summary.csv`，输出 method、K、BIC、conv、classification、runtime 和分层状态字段，适合放入补充材料或 README 摘要。

## 分层字段

| 字段 | 推荐值示例 | 含义 |
|---|---|---|
| `model_parity` | `same_model_family` | 统计模型框架一致 |
| `classification_parity` | `classification_parity`, `partial_classification_agreement`, `classification_discrepancy` | 分类层面对标 |
| `likelihood_agreement` | `likelihood_agreement`, `minor_likelihood_difference`, `likelihood_or_optimization_discrepancy` | BIC/loglik 层面对标 |
| `optimization_status` | `converged`, `fast_converged_r_review`, `local_optimum_review`, `optimization_review` | 收敛与局部最优解释 |
| `runtime_status` | `faster_than_R`, `similar_runtime`, `slower_than_R` | 运行时间状态 |

正式论文和 README 引用 `validation_summary.csv` 的分层结论，并结合 `comparison_summary.csv` 查看原始数值。

## true-K 验证

R reference 协议仍以 K2 为数值锚点。更高 K 的软件功能通过生成真值评估：

```powershell
python validation/benchmarks/full_model_matrix/scripts/run_matrix.py --single-input <single.csv> --multi-input <multi.csv> --out validation/reports/full_model_matrix/true_k_n100_nonthreshold --k-values 2,3,4,5 --rep 5 --single-maxiter 30 --multi-maxiter 30 --device cuda --dtype float64 --seed 20260710
```

保留的正式协议对所有单指标和多指标 K2-K5 单元统一使用 30 次迭代预算。
这会替代原来的单指标 10 次迭代 gate，而不是把 K3 `lcmm_beta` 作为模型特例。

四指标 K-selection 真值恢复位于
`validation/benchmarks/simulation_truth_recovery/`。拟合前删除生成标签，拟合后
再按 subject ID 回接评价。

## 轻量回归检查

```powershell
python tests/smoke_python_api.py
Rscript --vanilla r/smoke_test.R
python -m pytest tests -q
```

Python smoke 验证 import、generated data、小规模 CPU `hlme()` 和 posterior 输出。R smoke 在安装 `reticulate` 后，可通过 `FASTLCMM_PYTHON` 和 `PYTHONPATH` 指向本地源码树，完成小规模端到端 `hlme()`。

`mult_linear_beta` 小规模 fast-only 回归可使用：

```powershell
python validation/run_validation.py --suite multi --multi-methods mult_linear_beta --subjects 20 --timepoints 8 --ng 2 --rep 1 --maxiter 12 --skip-r --device cpu --gh-nodes 5 --timeout-sec 600 --out-root <scratch-output-root>
```

该检查用于确认 validation runner 路径和输出结构，而不是正式 R-vs-FastLCMM 结论。应确认 `comparison_summary.csv`、`validation_summary.csv`、`fit_statistics_summary.csv` 和 `rep_loglik_trace.csv` 正常生成，且 `optimization_notes.effective_start_maxiter` 与请求的 `maxiter` 一致。

## thresholds 分层运行策略

1. **Smoke**：`thresholds-subjects=10`、`rep=1`、`maxiter=10`、较小 `gh_nodes/r_thresholds_nmc`，用于确认路径和输出结构。
2. **中等规模专项检查**：`thresholds-subjects=20`、`rep=1`、`maxiter=50`，用于观察 matched integration 和 R convergence 状态。
3. **专项长时运行**：用于论文补充材料或专项性能表；运行记录包含 timeout、R workers、积分点数和停止条件。

当 R thresholds run 超时或 `conv=2` 时，结果归入 `optimization_status` 或 `runtime_status`，并说明积分设置。

## `lcmm_thresholds` rep=50 结果

单指标 `lcmm_thresholds` 已完成 `n=500, timepoints=24, K=2, rep=50, maxiter=10, r-workers=4` 的 R-vs-FastLCMM 验证。结果：

| 指标 | FastLCMM | R `lcmm` |
|---|---:|---:|
| loglik | `-13883.182319` | `-13883.141128` |
| BIC | `27828.511315` | `27828.428338` |
| conv | `1` | `1` |
| runtime | `62.03 s` | `780.53 s` |
| speedup | `12.58x` |  |
| R-vs-Fast ARI/aligned | `1.0 / 1.0` |  |
| BIC diff Fast-R | `0.082977` |  |

分层结论：`model_parity=same_model_family`、`classification_parity=classification_parity`、`likelihood_agreement=likelihood_agreement`、`optimization_status=converged`、`runtime_status=faster_than_R`。

## `mult_linear_thresholds` 验证范围

`mult_linear_thresholds` 保留为 thresholds-special 专项/补充验证。需要补充材料时，可从 `n=20, rep=5, maxiter=50, r_thresholds_nmc=100` 等有界配置开始，再根据运行时间和 convergence 状态扩展。


