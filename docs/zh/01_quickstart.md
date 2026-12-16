# 快速开始

## 安装

使用 Python 3.11 或更高版本，先安装适用于本机的 PyTorch，再从 [PyPI](https://pypi.org/project/fast-lcmm/1.2.3/) 安装。导入名为 `fast_lcmm`。

```text
python -m pip install fast-lcmm==1.2.3
```

论文复现使用 Python 3.11。取得固定版本，并创建独立环境：

```text
git clone https://github.com/yueritian/fast_lcmm.git
cd fast_lcmm
git checkout v1.2.3
python -m venv .venv
```

Windows PowerShell 使用 `.venv\Scripts\Activate.ps1` 激活环境；Linux/macOS 使用
`source .venv/bin/activate`。在该环境中安装适合本机 CPU 或 GPU 的 PyTorch，随后安装 FastLCMM：

```text
python -m pip install ".[dev,validation]"
```

## CPU 拟合示例

```python
from fast_lcmm import hlme, simulate_lcmm, summarytable

data = simulate_lcmm(n_subjects=50, n_timepoints=10, n_classes=2, seed=42)
data = data.drop(columns=["true_class"])
m1 = hlme(data, "Y ~ Time", subject="ID", ng=1, random="~ 1",
          rep=1, maxiter=100, seed=13, device="cpu", verbose=False)
m2 = hlme(data, "Y ~ Time", subject="ID", ng=2, random="~ 1",
          mixture="~ Time", B=m1, rep=5, maxiter=100, seed=13,
          device="cpu", verbose=False)
print(summarytable(m1, m2))
print(m2.pprob.head())
```

`B=m1` 使用单类拟合作为初始化依据，`ng` 是类别数，`rep` 是搜索起点数。
比较拟合统计量时，同时查看收敛状态与逐起点诊断。安装兼容的 CUDA PyTorch 后，
可用 `device="cuda"` 在 GPU 上拟合。

## 多指标拟合与标准误

[双指标示例](../../paper/examples/two_marker_example.py)生成输入，拟合 K=1–3，
并计算 K=2 的参数不确定性：

```text
python paper/examples/two_marker_example.py --fit --out replication_results/example
```

每个模型完成后立即保存。也可从可信的本地模型及原输入重新计算 SE：

```text
python paper/examples/two_marker_example.py --model MODEL.pt --input ORIGINAL.csv --out replication_results/saved_inference
```

模型范围、协方差尺度和数值状态见[多指标推断](09_multivariate_inference.md)。

## 检查与复现

```text
python -m pip install -r replication/requirements-replication.txt
python replication/validate_release.py --out replication_results/release_checks
python replication/run_default.py --out replication_results/default_cpu
```

版本检查核对源码、SE/API 与日志契约，不拟合模型。默认档执行代表性 CPU 拟合，不启动 R。
每条命令使用新的输出目录。[完整协议](../../replication/README.md)另含数值对照、
模拟恢复、规模和设备实验。

Python 使用不依赖 R。[R 接口](07_r_interface.md)说明如何从 R 调用本软件；
重新运行 lcmm 参照需要另装 R 和 lcmm。
