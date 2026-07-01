# 06 项目结构

1.0 目标目录结构：

```text
fast_lcmm/
  README.md
  LICENSE
  CITATION.cff
  CONTRIBUTING.md
  pyproject.toml
  requirements.txt
  src/
    fast_lcmm/
  tests/
  validation/
    README.md
    run_validation.py
    benchmarks/
      generated_data/
      synthetic_method_suite/
      multi_marker_suite/
  docs/
    assets/
      logo.png
    zh/
      01_quickstart.md
      02_api_reference.md
      03_feature_parity.md
      04_generated_data.md
      05_validation_protocol.md
      06_project_structure.md
      07_r_interface.md
  data/
    README.md
    generated/        # ignored
```

## 根目录

| 路径 | 用途 |
|---|---|
| `README.md` | GitHub 主页，包含 logo、简介、quickstart、功能状态、验证入口 |
| `LICENSE` | Apache License 2.0 |
| `CITATION.cff` | GitHub citation metadata |
| `CONTRIBUTING.md` | 贡献说明 |
| `pyproject.toml` | Python 包配置 |
| `requirements.txt` | pip 基础依赖 |

## 主程序

| 路径 | 用途 |
|---|---|
| `src/fast_lcmm/_fit.py` | `hlme` |
| `src/fast_lcmm/_lcmm.py` | `lcmm` |
| `src/fast_lcmm/_link.py` | link functions |
| `src/fast_lcmm/_multlcmm.py` | `multlcmm` |
| `src/fast_lcmm/_postfit.py` | 后处理、ARI、EPOCE、Wald 等 |
| `src/fast_lcmm/_result.py` | result object |
| `src/fast_lcmm/api.py` | public API alias |

## 单元测试

`tests/` 用于快速检查主程序基本行为，不承担完整 R 对标职责。

## 验证程序

`validation/` 用于公开复现 R-vs-FastLCMM 对标。社区人员主要看这里。

| 路径 | 用途 |
|---|---|
| `validation/run_validation.py` | 统一入口 |
| `validation/benchmarks/generated_data/generate_data.py` | 生成公开验证数据 |
| `validation/benchmarks/synthetic_method_suite/reference.R` | 单指标 R reference |
| `validation/benchmarks/synthetic_method_suite/run_fast_lcmm.py` | 单指标 FastLCMM |
| `validation/benchmarks/multi_marker_suite/reference.R` | 多指标 R reference |
| `validation/benchmarks/multi_marker_suite/run_fast_lcmm.py` | 多指标 FastLCMM |
