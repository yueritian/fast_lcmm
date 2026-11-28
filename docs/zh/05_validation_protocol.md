# 验证协议

## 论文实验

[复现说明](../../replication/README.md)提供当前的数值一致性、类别恢复、公开规模、
CPU/GPU 对照及授权 SICdb 小时级计算入口。

```text
python replication/run_default.py --out replication_results/default_cpu
python replication/run_full.py --device cpu --out replication_results/full_public
python replication/run_full.py --scope nonlinear --out replication_results/nonlinear
```

这些命令使用标明来源的 R 数值参照。需要重新拟合 R 参照时，显式使用
`run_public.py --with-r`。重新计时的协议与已保存的数值参照分别记录。

## 其他 R 对照套件

通用入口默认执行 R 和 FastLCMM。单指标示例：

```text
python validation/run_validation.py --suite single --subjects 500 --timepoints 24 --ng 2 --rep 50 --maxiter 10 --r-workers 4
```

`--suite multi` 用于多指标对照；`--generate-data --skip-r --skip-fast` 只生成输入。
其他套件和输出文件见 [validation/README.md](../../validation/README.md)。

Thresholds 对照需要显式设置积分和时间预算：

```text
python validation/run_validation.py --suite thresholds-special --thresholds-subjects 10 --timepoints 24 --ng 2 --rep 1 --maxiter 10 --r-workers 4 --gh-nodes 100 --r-thresholds-nmc 100 --allow-long-thresholds-r --timeout-sec 600
```

## 记录内容

保留输入校验值、种子、源码、模型公式、K、起点数、迭代与积分预算、硬件、软件版本、
收敛状态和实际耗时。分类比较先对齐标签；模拟真值只在拟合后按分析单位合并。
速度比较使用相同输入，并明确初始化、搜索和 I/O 的计时范围。

报告分别列出模型、分类、似然、优化和耗时结果。超时或资源停止保留实际终止原因，
不作为已经收敛的参照终点。
