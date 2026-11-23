# 01 快速开始

本文档用于从零开始安装、检查和运行 `fast_lcmm`。公开仓库示例只依赖 synthetic/generated validation data，不依赖任何本地临床数据。

## 1. 克隆项目

```powershell
git clone https://github.com/yueritian/fast_lcmm.git
cd fast_lcmm
git checkout v1.1.1.dev1
```

## 2. 安装 Python 环境

推荐 Python 3.11 或 3.12。CUDA 不是 smoke test 的必要条件；最小检查默认使用 CPU。

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e .[dev,validation]
```

只安装运行和验证依赖时可使用：

```powershell
python -m pip install -e .[validation]
```

## 3. 可选的 R 参照环境

R 仅用于运行 reference validation，不是 FastLCMM 主程序的必要运行条件。验证环境建议安装 R 和 `lcmm`：

```powershell
Rscript --vanilla -e "library(lcmm); packageVersion('lcmm')"
```

推荐配置：

| 项目 | 建议 |
|---|---|
| R | 4.5.1 或更新版本 |
| `lcmm` | 2.2.2 或更新版本 |
| R workers | 4 |

## 4. 运行 Python smoke 和单元测试

先运行最小 Python 入口检查：

```powershell
python tests/smoke_python_api.py
```

再运行单元测试：

```powershell
python -m pytest tests -q
```

## 5. 最小 Python 示例

```python
from fast_lcmm import hlme, postprob, simulate_lcmm

df = simulate_lcmm(n_subjects=200, n_timepoints=24, seed=20260613)

fit = hlme(
    df,
    "Y ~ Time + I(Time^2)",
    subject="ID",
    ng=2,
    random="~ 1",
    mixture="~ Time + I(Time^2)",
    rep=20,
    maxiter=10,
    device="cpu",
    dtype="float64",
    seed=13,
    verbose=False,
)

print(fit.BIC)
print(postprob(fit).head())
```

如果没有 CUDA GPU，可以把 `device="cuda"` 改成 `device="cpu"`。

## 6. 运行验证入口

只生成 synthetic data，不运行 R 或 FastLCMM：

```powershell
python validation/run_validation.py --suite single --generate-data --skip-r --skip-fast --subjects 500 --timepoints 24
```

单指标常规对标，默认不包含 thresholds：

```powershell
python validation/run_validation.py --suite single --subjects 500 --timepoints 24 --ng 2 --rep 50 --maxiter 10 --r-workers 4
```

多指标常规对标：

```powershell
python validation/run_validation.py --suite multi --subjects 500 --timepoints 24 --ng 2 --rep 50 --maxiter 10 --r-workers 4
```

单指标 `thresholds` 单独运行：

```powershell
python validation/run_validation.py --suite single --single-methods lcmm_thresholds --subjects 500 --timepoints 24 --ng 2 --rep 50 --maxiter 10 --r-workers 4 --timeout-sec 7200
```

多指标 `linear+thresholds` 有界小样本验证：

```powershell
python validation/run_validation.py --suite thresholds-special --thresholds-subjects 10 --timepoints 24 --ng 2 --rep 1 --maxiter 10 --r-workers 4 --gh-nodes 100 --r-thresholds-nmc 100 --allow-long-thresholds-r --timeout-sec 600
```

## 7. 输出位置

| 路径 | 说明 |
|---|---|
| `validation/data/generated/` | generated validation datasets |
| `validation/reports/benchmarks/` | validation outputs |

这两个目录默认不提交到 GitHub。

## 8. 快速 smoke 检查汇总

最小 Python API 检查：

```powershell
python tests/smoke_python_api.py
```

R wrapper 检查：

```powershell
Rscript --vanilla r/smoke_test.R
```

源码树内测试 R wrapper 时，如果 Python 环境尚未安装 FastLCMM，可临时设置：

```powershell
$env:FASTLCMM_PYTHON="C:\path\to\python.exe"
$env:PYTHONPATH="C:\path\to\fast_lcmm\src"
Rscript --vanilla r/smoke_test.R
```

这些 smoke 检查只确认包入口、数据生成、小规模拟合和 posterior 输出是否可用，不替代 R `lcmm` 对标验证。

