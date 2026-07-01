# 02 API 说明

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

多指标 common latent process 模型。当前 1.0 代码支持每个 marker 指定不同 outcome link。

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

当前支持：

- 多个 marker 共享一个 latent process；
- outcome-specific intercept；
- outcome-specific loading；
- outcome-specific residual standard deviation；
- 多指标 `linear`、`beta`、`splines`、`thresholds` link；
- nonlinear / ordinal 多指标 link 下的 random intercept。

注意：

- `linear+thresholds` 计算量明显更大，验证程序中单独作为 `thresholds-special` 小样本 case，并设置 timeout。
- 多指标 nonlinear / ordinal link 当前不支持 random slope；如传入 `random="~ Time"` 会直接报错。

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

