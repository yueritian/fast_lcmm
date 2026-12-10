# 功能范围

## 模型

| 能力 | FastLCMM |
|---|---|
| Gaussian 单指标模型 | `hlme()`；随机截距/斜率、类别成员协变量、BM/AR 残差相关 |
| 单指标潜在过程 | `lcmm()`；linear、beta、I-spline 和 thresholds 链接 |
| 多指标共同潜在过程 | `multlcmm()`；指标特异链接 |
| 轨迹固定效应 | 截距和单个时间变量的一至五次连续原始幂次；不支持额外固定协变量 |
| 类别特异项 | 包含全部固定时间项；不支持部分 mixture |
| 多初值搜索 | `rep`、可复现种子、起点策略与逐起点诊断 |
| 替代局部解 | 通过模型搜索接口保留和检查 |
| 执行环境 | CPU 或单个 CUDA 设备 |
| 纵向与生存联合模型 | 未实现 |
| 多指标类别成员协变量 | 未实现 |

公式和参数组合见 [API 参考](02_api_reference.md)。

## 结果与推断

| 输出 | 接口 |
|---|---|
| 对数似然、AIC、BIC | 结果属性及 `summarytable()` |
| 后验类别概率 | `.pprob`、`postprob()` |
| 预测与轨迹 | `predict_y()`、`plot_trajectories()` |
| 搜索诊断 | 逐起点记录、`plot_rep_logliks()` |
| 连续多指标协方差、SE 和区间 | 共同随机截距模型的 `inference_mult.infer()`；支持 linear、beta、I-spline |
| 单指标 SE 与 Wald 对比 | 完整收敛状态的 Hessian 路径 |

多指标推断检查观测信息并返回数值状态，暂不支持多指标有序链接和随机斜率 SE。
具体条件见[推断说明](09_multivariate_inference.md)。

预测是原始指标尺度上的固定效应位置；非线性逆链接没有积分成边际均值。
预测区间和有序类别概率未提供。EPOCE 使用完整的 Gaussian 保存状态；
`externVar`、`VarExpl` 为部分支持。

## 验证记录

[论文协议](../../replication/README.md)覆盖连续结果数值参照、类别恢复、非线性模型
和性能实验。其他 thresholds 实验在[验证目录](../../validation/README.md)中
单独记录积分设置和运行预算。

| 字段 | 含义 |
|---|---|
| `model_parity` | 统计模型是否一致 |
| `classification_parity` | ARI 与标签对齐后的一致率 |
| `likelihood_agreement` | 对数似然与 BIC 差异 |
| `optimization_status` | 收敛、局部解及起点敏感性 |
| `runtime_status` | 实测时间与时间比较 |

每项实验保留实际模型设置和源码标识。功能实现与已运行协议分别列明，便于查找对应证据。
