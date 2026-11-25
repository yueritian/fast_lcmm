# 04 Generated Data 与公开数据边界

下述规则针对日常生成输出；`paper/replication/`内固定的公开合成参照及`replication/evidence/`汇总证据是明确归档的例外。临床原始记录及临床拟合状态仍不纳入仓库。

FastLCMM 的公开验证使用 synthetic/generated data，并在生成脚本中固定随机种子、样本量、时间点数、类别结构和噪声设置。这样做的目标是让模型对标、分类对标、BIC/loglik 对标和 runtime 对标可以在没有任何私有数据访问权限的情况下复现。

## 公开仓库包含

| 内容 | 是否提交 | 说明 |
|---|---|---|
| 数据生成脚本 | 是 | 位于 `validation/benchmarks/generated_data/` |
| R reference 脚本 | 是 | 位于 `validation/benchmarks/*/reference.R` |
| FastLCMM benchmark runner | 是 | 位于 `validation/benchmarks/*/run_fast_lcmm.py` |
| validation protocol | 是 | 位于 `validation/README.md` 与 `docs/zh/05_validation_protocol.md` |
| generated CSV/parquet | 否 | 由用户本地运行脚本生成 |
| benchmark logs/results | 否 | 默认写入 `validation/reports/benchmarks/` |

## 不提交的数据类型

公开 GitHub 仓库不应包含：

- 未公开或受访问控制的临床数据；
- 本地 derived parquet/csv；
- 病例级研究输出；
- 依赖本机绝对路径才能运行的示例；
- 下游项目的私有数据处理产物。

## 生成数据命令

只生成 synthetic data：

```powershell
python validation/run_validation.py --suite single --generate-data --skip-r --skip-fast --subjects 500 --timepoints 24
```

生成用于模型族矩阵的 true-K 数据：

```powershell
python validation/benchmarks/generated_data/generate_data.py --subjects 100 --timepoints 24 --classes 4 --seed 20260712
```

`--classes` 支持 K2-K5。K2 保持原公开 R-reference DGP 不变，新增类别用于
FastLCMM 基于真值的功能验证。

生成后数据位于：

```text
validation/data/generated/
```

该目录默认不提交。

## 结果复现原则

公开 benchmark 应同时记录：

- FastLCMM version / commit；
- Python、PyTorch、CUDA 或 CPU 信息；
- R version 和 `lcmm` version；
- 随机种子；
- `subjects`、`timepoints`、`ng`、`rep`、`maxiter`；
- optimizer strategy 和 start strategies；
- R workers；
- timeout 设置；
- `validation_summary.csv` 的分层结论。

## 下游真实数据应用

真实医学数据应用应放在相应数据项目中完成数据抽取、清洗和队列构建；FastLCMM 仓库只作为建模引擎和公开 synthetic validation 的承载仓库。下游项目可以调用 FastLCMM API，但不应把受控数据或本地病例级输出复制到 FastLCMM 公开仓库。

