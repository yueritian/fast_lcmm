# 生成数据

公开实验使用合成纵向数据，固定随机种子、类别结构、观测时间和噪声设置，无须 SICdb 访问权限。

## 论文输入

重新生成数值参照及类别恢复实验的输入：

```text
python replication/run_public.py --generate-only --out replication_results/public_inputs
```

生成独立的四指标规模基准输入：

```text
python replication/make_large_synthetic_data.py --out replication_results/scale_input
```

规模基准包含 6,000 个分析单位、240,000 行记录。后续拟合使用生成的
`MANIFEST.json`；命令和输入核对方法见[复现说明](../../replication/README.md)。

## 其他模拟

```text
python validation/benchmarks/generated_data/generate_data.py --subjects 100 --timepoints 24 --classes 4 --seed 20260712
```

该生成器支持 K=2–5。各套件使用的生成器见[验证目录](../../validation/README.md)。

## 数据保存

参照归档保留公开合成输入和参照输出，`replication/evidence/` 保存汇总结果及校验值。
新运行输出在本地生成，由 Git 忽略。临床记录、临床后验和临床拟合状态不随公开材料分发。

每项实验记录输入校验值、种子、模型设置、实际源码、软件版本、设备、优化预算和计时范围。
