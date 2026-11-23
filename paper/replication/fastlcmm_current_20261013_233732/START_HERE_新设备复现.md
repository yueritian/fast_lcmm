# FastLCMM 当前源码与论文复现材料

这是2026-10-13中文审阅与新设备验收包，不是最终英文投稿包。根目录安装当前源码；历史对照在单独的 historical 目录执行。每个数值任务绑定其实际源码，历史耗时不能改称当前版本重新计时。

建议 Python3.11，建立独立虚拟环境后先按 PyTorch 官方安装说明选择 CPU 或与驱动匹配的 CUDA 版本，再在解压目录安装：

```text
python -m pip install -e .
python -m pip install -r requirements-replication.txt
python replicate.py verify
python replicate.py preflight
python replicate.py plan
```

requirements-base-pinned.txt 与 HISTORICAL_ENVIRONMENT.json 记录既有实验依赖；它们不打包 Python/R 运行时，也不替代新设备安装验收。纯 CPU 可运行公开例子与当前非线性任务。精确的30候选模拟协议和全量GPU实验需要CUDA。

先执行单个公开组。输出目录必须是包外不存在的新目录，每一组可单独运行、核对和保留。以下 out 路径只是示例，请自行指定。

```text
python replicate.py public --select beta_control --out ../replay_beta_control
python replicate.py public --select beta_difficult --out ../replay_beta_difficult
python replicate.py public --select spline --out ../replay_spline
python replicate.py demo --out ../replay_cpu_demo
python replicate.py figures --out ../replay_figures
```

public 是当前完整拟合及保存状态独立审计，生成 ACCEPTANCE.json；figures 只从汇总CSV重新绘图，不执行拟合。默认 public 运行三个公开组的12个任务，可用 --select 逐组执行。BIC容差0.001、总score上限1e-4、原始信息矩阵与后验数值检查构成验收条件，耗时不作为通过阈值。跨环境的局部搜索差异如实报告，不用较宽容差冒充相同终点。

```text
python replicate.py simulation --select clean_k2_core4_n300_t12 --out ../replay_simulation1
python replicate.py small-real --authorized-sicdb --sicdb-subset50 YOUR_LOCAL_SUBSET50.csv --select mode3_low_K5 --out ../replay_small_real
python replicate.py sicdb --authorized-sicdb --sicdb-input YOUR_LOCAL_FULL.parquet --out ../replay_full_hourly
```

simulation 使用论文完整网格的冻结源码、原始起点策略、原始候选数，每候选重新拟合K1。small-real 按模型依赖自动补齐较低K；可选 mode3_regular_K5 或 final_same_B_K5，后者补齐相同起点的单来源控制。sicdb 运行当前K1、K2单/两来源和K3–5六个任务。受限数据必须自行取得合法授权，不随包提供。输入文件要匹配固定文件校验值；若授权预处理输出的文件编码不同，可提供由 sicdb_raw_pipeline/audit_frozen.py 生成且通过的 --sicdb-audit-report，不能只按样本量放行。原始表独立重建的程序已提供，真实原始表的全链路重建尚需另行验收。

模型和审计逐任务执行。每一步保留 RESULT.json、VERIFIED.json、后验CSV、完整模型以及逐起点检查点；模型与个体输出留在执行者本地，不应回传公开仓库。jobs 中保存标准输出、错误、资源采样和停止原因，PROGRESS.json 保存已完成任务。Ctrl+C 会结束当前流程并保留文件；此前成功任务可通过 accept 单独复核。当前控制器不自动覆盖或续跑已有目录，下一次使用新目录。默认每子任务40分钟、进程树RSS3GiB上限，可显式调整 --timeout-sec/--max-rss-gib。psutil 是资源限制所需依赖。原始数据库预处理的临时磁盘和内存预算见独立管线说明。

历史八项小模型、五项中规模R参照、同期计时与设备消融：在 historical 目录阅读其 START_HERE_新设备验收.md，并使用该目录的 replicate.py。该入口默认核查文件，R只有显式 --with-r 才会启动。归档R数值用于核对；只有重跑两端并控制协议才能获得新设备的配对计时。历史入口的 truth 对应旧实验，不替代根目录 simulation 的更新30候选验证。

如果需要独立重新生成表6的高K R终点，可在已授权输入上显式运行以下单独入口。它保留原R程序的模型、随机种子及搜索设置，只增加可移植输入/输出路径；每次只启一个R工作进程，默认总预算30分钟，日志、阶段输出和停止原因均留存。未完成结果不能冒充完整R参照。本包整理与验收未执行此命令。

```text
python replicate_r_small_reference.py --with-r --authorized-sicdb --sicdb-subset50 YOUR_LOCAL_SUBSET50.csv --fast-results ../replay_small_real --out ../replay_R_reference
```

表6的ARI_R需要原始住院级分类才能重新计算；公开包不能分发这些临床分类。上述入口在读者本地生成新的R分类并与当地Fast结果核对，输出新的汇总CSV，不保证不同R环境重复相同局部终点。

源码许可为Apache-2.0。主文DOCX、MD、29条参考文献、六组图的PNG/PDF/SVG/TIFF与所有汇总CSV已附。旧稿不会被覆盖。当前包的文件/环境检查与新设备完整数值复现是两个验收阶段；通过本包核查不表示完成第二阶段。
