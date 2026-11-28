# 项目结构

| 路径 | 内容 |
|---|---|
| `src/fast_lcmm/` | 似然、拟合、搜索、结果对象与参数推断 |
| `docs/en/`、`docs/zh/` | 用户文档 |
| `r/` | 可选的 reticulate 接口 |
| `tests/` | API、数值、优化、日志和恢复测试 |
| `replication/` | 论文协议、公开生成器和版本检查 |
| `replication/evidence/` | 汇总数值结果与来源记录 |
| `replication/RELEASE_SOURCE.json` | 当前源码与安装包校验值 |
| `validation/benchmarks/` | 其他 R 对照与模拟套件 |
| `paper/examples/` | 可独立运行的示例 |
| `paper/figures/`、`paper/tables/` | 选定的图形与汇总表来源 |
| `paper/replication/fastlcmm_current_20261013_233732/` | 历史公开参照归档 |

## 主程序模块

| 模块 | 用途 |
|---|---|
| `_fit.py` | Gaussian `hlme` 拟合 |
| `_lcmm.py`、`_link.py` | 单指标潜在过程模型及链接函数 |
| `_multlcmm.py` | 多指标模型与多初值拟合 |
| `_selection.py`、`_modes.py` | 模型搜索与局部解保留 |
| `_result.py`、`_state.py` | 结果对象与状态保存 |
| `_postfit.py` | 预测、绘图及其他拟合后工具 |
| `inference_mult.py` | 多指标观测信息推断 |
| `api.py`、`__init__.py` | 公开接口 |

新运行结果写入已忽略的 `replication_results/` 或 `validation/reports/`。
临床输入和临床模型状态保存在具有授权的本地位置。作者工作稿与稿件编辑工具不纳入软件跟踪。
