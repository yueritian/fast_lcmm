# 02 API 说明

> **1.1.1.dev0（2026-10-05）：执行验收进行中。** 单指标 hlme/lcmm 支持
> `dtype="auto"`（float64）、`"float64"` 或 `"float32"`，bootstrap 保持
> 拟合精度。fixed 支持截距与一个时间
> 变量的连续原始幂，最高五次，如 `Time + I(Time^2)` 或
> `poly(Time, 2, raw=TRUE)`。`mixture=None` 使全部固定时间项具有类别特异
> 系数；部分 mixture、额外固定协变量及正交多项式会显式报错。
>
> LCMM 默认估计类别先验，固定第一类潜在截距及潜在残差尺度；不支持
> LCMM 残差相关、ordinal 随机斜率。Gaussian HLME 保留 BM/AR，公开
> loglik/AIC/BIC 为原始响应尺度。predict_y 返回原始指标尺度的固定效应
> 位置，非线性逆链接不等同于积分后的边际均值。新受试者使用拟合先验，
> 必要时须提供 classmb 协变量。多指标输出有 outcome 列，可指定
> `outcome=...`；预测区间及 ordinal 类别概率暂不支持。
>
> Hessian SE 要求完整、已收敛的单指标模型状态及有效信息矩阵，缓存完整
> 协方差用于 Wald 对比。EPOCE 只支持完整 Gaussian 状态，是边际评分。
> 缺少状态的旧产物不会被近似重建；时间样条 bootstrap/B 暂不支持。
> Bootstrap 至少需 max(10, 请求数//5) 次收敛重复。
> 详见[修复报告](../reviews/fix_report_20261005.md)。

本文档说明当前公开 API 的用途、主要参数和适用场景。

## `hlme`

Gaussian 单指标 latent class mixed model。

```python
from fast_lcmm import hlme

fit = hlme(
    data,
    "Y ~ Time + I(Time^2)",
    subject="ID",
    ng=2,
    random="~ 1",
    mixture="~ Time + I(Time^2)",
    classmb=None,
    nwg=True,
    idiag=False,
    rep=50,
    maxiter=10,
    seed=13,
    device="cuda",
    verbose=False,
)
```

| 参数 | 含义 |
|---|---|
| `data` | pandas DataFrame，长表格式 |
| `fixed` | 固定效应公式，例如 `"Y ~ Time + I(Time^2)"` |
| `subject` | 个体 ID 列 |
| `ng` | 潜在类别数，常用 `1,2,3,4` 做比较 |
| `random` | 随机效应公式，当前支持随机截距和随机斜率 |
| `mixture` | 类别特异的时间轨迹项 |
| `classmb` | 类别成员概率协变量，例如 `"~ X1 + X2"` |
| `nwg` | 是否允许类别特异残差尺度 |
| `idiag` | 随机效应协方差是否使用对角结构 |
| `rep` | 多起点重复次数 |
| `maxiter` | 每个起点最大优化迭代数 |
| `seed` | 共享 CPU `float64` 多起点随机流的基础种子 |
| `device` | `"cuda"` 或 `"cpu"` |

## `lcmm`

单指标 latent process model，支持 outcome link。

```python
from fast_lcmm import lcmm

fit = lcmm(
    data,
    "Y ~ Time + I(Time^2)",
    subject="ID",
    ng=2,
    random="~ 1",
    mixture="~ Time + I(Time^2)",
    link="linear",
    rep=50,
    maxiter=10,
    seed=13,
    device="cuda",
    verbose=False,
)
```

| link | 说明 | R 对标 |
|---|---|---|
| `linear` | 连续指标线性 link | `link="linear"` |
| `beta` | 0-1 区间指标 | `link="beta"` |
| `splines` | 非线性连续 link | `link="5-quant-splines"` |
| `thresholds` | 有序分类指标 | `link="thresholds"` |

Python 端使用清晰的参数，不需要解析 R 风格 link 字符串；R 对标脚本负责映射参数。

## `multlcmm`

多指标 common latent process 模型，支持为每个 marker 指定不同 outcome link。

```python
from fast_lcmm import multlcmm

fit = multlcmm(
    data,
    "Y_cont1 + Y_ord ~ Time + I(Time^2)",
    subject="ID",
    ng=2,
    random="~ 1",
    link=["linear", "thresholds"],
    n_categories={"Y_ord": 4},
    rep=50,
    maxiter=10,
    gh_nodes=10,
    device="cuda",
    verbose=False,
)
```

| link | 说明 |
|---|---|
| `linear` | 连续 Gaussian marker |
| `beta` | 0-1 区间 marker |
| `splines` | 非线性连续 marker |
| `thresholds` | 有序分类 marker |

高级复现和验证控制参数：

| 参数 | 含义 |
|---|---|
| `device` | `"cuda"` 或 `"cpu"`；CUDA 是主要加速目标 |
| `dtype` | `"auto"`、`"float32"` 或 `"float64"`；需要数值可比性时应显式使用 `float64` |
| `seed` | CPU random-start stream 的基础种子 |
| `B` | 可选的一类模型或已有拟合结果，用作 minit/start model |
| `start_strategies` | 多起点方案；传入 `B` 时 `None` 使用多样化默认循环，不传 `B` 时使用带 seed 的独立随机起点 |
| `optimizer_strategy` | 优化流程，默认 `"staged"` |
| `gh_nodes` | ordinal 模型的积分预算；支持的连续高斯 latent-process 路径采用解析随机效应积分 |

start strategy 约定：

- 传入 `ng=1` 的 `B` 时，默认循环为
  `trajectory_kmeans,residual_quantile,time_slope,link_mean,random_minit`；
- 不传 `B` 时：带 seed 的独立随机起点；
- `rep >= 5` 时可覆盖一轮完整默认循环；
- `lcmm_gridsearch_like` 可作为显式的 R-compatible 起点向量采样方案。

当前支持：

- 多个 marker 共享一个 latent process；
- 在共同 latent-process 尺度上的 marker-specific link；
- outcome-specific residual standard deviation；
- 多指标 `linear`、`beta`、`splines`、`thresholds` link；
- nonlinear / ordinal 多指标 link 下的 random intercept。

注意：

- 显式指定依赖 minit 的 `start_strategies` 时必须传入 `B`；FastLCMM 会直接报错，不会静默忽略请求的策略。
- 模型尺度、正值/单调约束变换及 R-like 起点向量映射见[参数化与约束优化](08_parameterization.md)。
- `linear+thresholds` 计算量明显更大，验证程序中单独作为 `thresholds-special` 小样本 case，并设置 timeout。
- 多指标 nonlinear / ordinal link 当前不支持 random slope；如传入 `random="~ Time"` 会直接报错。
- float64、多指标、全线性链接、随机截距模型可在末端进行有规模上限的精修（最多 64 个可识别自由参数）。仅优化器内部按患者数缩放目标，收敛仍以总 score ≤`1e-4` 判定。Newton 步要求正定局部曲率；保护边界仍生效或精修失败时不据此认定收敛。轨迹保存在 `rep_diagnostics`，此步骤不估计标准误。
- 多指标 `linear+beta` 的数值一致性仍未解决：缓存 R 终点未收敛，两端优化终点有差异，不能将分类相同解释为似然等价。该局限不等同于单指标 beta；后者已经通过当前连续参照验证。

## Post-fit API

| 函数 | 用途 |
|---|---|
| `summarytable()` | 多个模型的摘要表 |
| `postprob()` | 后验类别概率 |
| `plot_trajectories()` | 轨迹图 |
| `plot_rep_logliks()` | 多起点 log-likelihood 图 |
| `adjusted_rand_index()` | ARI 分类一致性 |
| `hessian_se()` | Hessian 标准误 |
| `ci_beta()` | fixed effects 置信区间 |
| `wald_test()` | Wald 检验 |
| `predict_y()` | 预测轨迹 |
| `epoce()` | out-of-sample 评分 |
| `Diffepoce()` | 两个 EPOCE 结果比较 |
| `WaldMult()` | 多参数 Wald 检验入口 |
| `externVar()` | 外部变量分析入口 |
| `VarExpl()` | 解释方差入口 |

## R 封装调用方式

后续如果提供 R 包装层，建议 R 侧只负责：

1. 接收 R data.frame 和公式；
2. 转为 reticulate / Python pandas；
3. 调用 Python `fast_lcmm`；
4. 返回 R 友好的 summary、postprob 和 plots。

示意：

```r
library(reticulate)
fl <- import("fast_lcmm")

fit <- fl$hlme(
  data,
  "Y ~ Time + I(Time^2)",
  subject = "ID",
  ng = 2L,
  random = "~ 1",
  mixture = "~ Time + I(Time^2)",
  rep = 50L,
  maxiter = 10L,
  device = "cuda",
  verbose = FALSE
)
```
