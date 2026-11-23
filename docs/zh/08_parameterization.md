# 08 参数化与约束优化

FastLCMM 在结果中报告可解释的模型参数，但对部分受约束参数采用无约束的
内部尺度进行优化。这些变换用于保证正值、协方差矩阵正定或 link 单调，
不会改变所拟合的 likelihood 模型。

## Common latent process 的识别

公开的多指标 link-based 路径先用每个 marker 自己的 link 映射到共同的
latent-process 尺度。第一类 latent intercept 固定为 0，marker link 的
intercept 吸收位置平移；共享 random intercept 时，其 latent 方差固定为 1
以识别尺度。latent fixed effects 在这个已识别的 common latent-process
尺度上返回。

## 内部约束变换

| 模型量 | 内部参数化 | 结果中报告的量 |
|---|---|---|
| marker 残差标准差 | `sigma = exp(log_sigma)` | 正的标准差 |
| 需要估计的随机效应协方差 | 下三角自由参数，对角线取指数 | `D = L L^T` |
| 可训练 linear link 尺度 | `exp(log_scale)` | 正尺度 |
| beta link 尺度 | `exp(log_beta4)` | 正的 `beta4` |
| beta link shape | 按 R `lcmm` 的形式由 `beta1`、`beta2` 做指数映射 | link 使用的正 beta shape 参数 |
| I-spline 截距后的系数 | `raw_coef^2` | 非负单调增量 |
| 首个 threshold 后的增量 | `raw_delta^2` | 有序 thresholds |

likelihood 计算中还使用数值截断以避免溢出或退化尺度；这些是数值保护，
不是额外的公开模型参数。

## 结果参数尺度

`MultLCMMResult` 返回完成相应约束变换后的残差标准差、随机效应协方差和
link 参数。`outcome_intercepts` 与 `outcome_loadings` 是撤销标准化后在原始
marker 尺度上的兼容性摘要；公开 link-based `multlcmm` 路径不会在 marker
links 之外再叠加一套 marker-specific intercept/loading measurement model。
`log_sigma`、`raw_coef`、`raw_delta` 等名称属于内部实现，不是公开拟合参数。

link 参数字典保留 raw spline 和 threshold 系数，以便精确重建拟合后的
link；单调 spline 增量和有序 thresholds 按上表的平方增量规则得到。

## 初始化参数尺度

`random_minit` 和 `lcmm_gridsearch_like` 通过 `B` 使用 `ng=1` 模型。
R-like full-vector 抽样先把正值参数转换到模型尺度，使用带 seed 的 PyTorch
CPU `float64` 随机流生成起点，再映射回内部优化尺度，之后才在指定设备上
优化。完整起点一致还要求 `B`、协方差与数据完全相同。默认多样化循环仍含
部分设备相关随机消耗，同 seed 不能保证 CPU/CUDA 起点逐张量一致。严格计时
重放并核对保存参数；后续优化路径也不保证逐位相同。诊断中的
`single_cpu_rng_stream` 是扰动随机流的意图标签，不能作为跨设备一致性的证据。

这些变换只影响起始值，不会重缩放观测数据，不会读取 simulation truth
labels，也不会改变拟合时计算的 likelihood。

## 复现要求

- 显式设置 `seed`，以复现 CPU 生成的起点序列。
- 严格数值验证和论文级 ICU 运行使用 `dtype="float64"`。
- 每次 benchmark 记录 `B`、`rep`、`maxiter`、`start_strategies`、
  `optimizer_strategy`、`gh_nodes`、`device` 和 `dtype`。
- CPU/CUDA 一致性应表述为给定容差下的数值一致，而不是逐位相同的优化路径。
