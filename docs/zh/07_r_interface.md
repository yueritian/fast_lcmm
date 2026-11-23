# 07 R 接口

FastLCMM 的主实现是 Python 包。为了方便 R 用户快速试用，仓库提供一个基于 `reticulate` 的轻量 R wrapper：

```text
r/fastlcmm.R
```

这不是 CRAN 风格的完整 R 包，而是一个可 `source()` 的桥接脚本。它调用 Python `fast_lcmm` API，不改变核心模型实现。

## 安装准备

先在 Python 环境中安装 FastLCMM：

```powershell
python -m pip install -e .[validation]
```

在 R 中安装 `reticulate`：

```r
install.packages("reticulate")
```

## Smoke 测试

在仓库根目录运行：

```powershell
Rscript --vanilla r/smoke_test.R
```

该脚本总会检查 `r/fastlcmm.R` 是否可以 `source()`。如果 R 环境已安装 `reticulate`，且对应 Python 环境可以 `import fast_lcmm`，脚本会继续运行一个很小的 `hlme()` 端到端拟合。

如果需要指定 Python，可设置环境变量。源码树内测试时，可以同时把 `PYTHONPATH` 指向本地 `src`：

```powershell
$env:FASTLCMM_PYTHON="C:\path\to\python.exe"
$env:PYTHONPATH="C:\path\to\fast_lcmm\src"
Rscript --vanilla r/smoke_test.R
```

## 最小示例

```r
source("r/fastlcmm.R")

# 可选：指定 reticulate 使用的 Python。
# fastlcmm_configure(python = "/path/to/python")

df <- fastlcmm_simulate_lcmm(n_subjects = 100, n_timepoints = 12, seed = 20260613)

fit <- fastlcmm_hlme(
  df,
  fixed = "Y ~ Time + I(Time^2)",
  subject = "ID",
  ng = 2,
  random = "~ 1",
  mixture = "~ Time + I(Time^2)",
  rep = 5,
  maxiter = 5,
  device = "cpu"
)

fastlcmm_bic(fit)
head(fastlcmm_postprob(fit))
```

## 当前范围

R wrapper 暴露以下入口：

| R wrapper | Python API |
|---|---|
| `fastlcmm_hlme()` | `fast_lcmm.hlme()` |
| `fastlcmm_lcmm()` | `fast_lcmm.lcmm()` |
| `fastlcmm_multlcmm()` | `fast_lcmm.multlcmm()` |
| `fastlcmm_postprob()` | `fast_lcmm.postprob()` |
| `fastlcmm_bic()` | result `.BIC` |
| `fastlcmm_loglik()` | result `.loglik` |

R `lcmm` 仍然是 validation 里的参考实现；这里的 R wrapper 是为了让 R 用户方便调用 FastLCMM 的 Python 引擎。


## 测试状态

当前 R wrapper 已通过 `r/smoke_test.R` 检查：在安装 `reticulate` 后，指定 Python 并通过 `PYTHONPATH` 指向本地 `src` 时，可完成小规模 `hlme()` 端到端拟合。正式发布前建议在安装后的 Python 环境中再跑一次同一 smoke。

`fastlcmm_multlcmm()` 会显式透传 `B`、`start_strategies`、
`optimizer_strategy`、`gh_nodes`、`device`、`dtype` 和 `seed`。不传 `B`
时，Python 引擎使用带 seed 的独立随机起点；传入 `ng=1` 的 `B` 时，默认按
`trajectory_kmeans`、`residual_quantile`、`time_slope`、`link_mean` 和
`random_minit` 循环生成多样化起点。smoke test 同时检查 `dtype` 和 `seed`
是否正确透传。

`fastlcmm_hlme()` 与 `fastlcmm_lcmm()` 同样透传 `seed`，其多起点顺序消费
一个共享 CPU 随机流。

## 已完成的 R wrapper smoke 结果

当前已验证 R 包 `reticulate` 路径可完成源码树 smoke；通用命令如下：

```powershell
$env:FASTLCMM_PYTHON="C:\path\to\python.exe"
$env:PYTHONPATH="C:\path\to\fast_lcmm\src"
Rscript --vanilla r/smoke_test.R
```

结果包括：Python import 可用、`fast_lcmm` version 可读取、小规模 `hlme()` 拟合成功、BIC 和 posterior rows 可从 R 侧取得。如果 FastLCMM 已安装到目标 Python 环境，则不需要设置 `PYTHONPATH`。

