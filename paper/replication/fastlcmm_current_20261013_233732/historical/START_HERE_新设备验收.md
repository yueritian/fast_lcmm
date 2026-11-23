# 新设备源码与复现验收

此包用于中文稿确认期间的独立设备验收，暂不作为最终英文投稿包。完整当前源码、两份历史源码快照、公开模拟输入、冻结R数值参照、九份汇总CSV、五幅图及生成程序、SICdb独立原始表处理程序均已纳入。受限原始数据、住院级输入、真实分类概率和真实模型对象不随包分发。

## 1. 解压及独立安装

建议安装64位Python 3.11，并在解压目录之外创建全新环境。避免沿用旧项目环境或依赖旧电脑路径。以下命令均从解压后的包根目录运行，输出目录位于包外。

```powershell
py -3.11 -m venv ../fastlcmm_env
../fastlcmm_env/Scripts/python.exe -m pip install --upgrade pip setuptools wheel
../fastlcmm_env/Scripts/python.exe -m pip install -r requirements-base-pinned.txt
../fastlcmm_env/Scripts/python.exe -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cpu
../fastlcmm_env/Scripts/python.exe -m pip install --no-deps .
```

GPU验收时，将CPU版PyTorch安装命令替换为与驱动相符的GPU版；论文记录为torch 2.11.0+cu130、CUDA 13.0。不要在同一环境混装CPU/GPU轮子。Linux/macOS对应环境解释器位于`../fastlcmm_env/bin/python`；无CUDA时只验收CPU流程。

后续代码中的`python`均指新环境解释器，不是系统默认解释器。可显式写全路径，或激活该环境。

## 2. 先校验和检查安装

```powershell
python replicate.py verify
python replicate.py preflight --import-check
python replicate.py plan
```

verify仅检查清单和SHA256；preflight检查依赖及安装位置、不拟合、不启动R。安装代码必须与包内当前源码一致。plan列出样本量、行数、指标数、K、起点和预算，不执行任务。

## 3. 分阶段运行公开材料

```powershell
python replicate.py figures --out ../result_figures
python replicate.py generate --out ../result_generated
python replicate.py demo --out ../result_cpu_demo
python replicate.py public --device cpu --select n50_lcmm_linear --out ../result_first_case
python replicate.py public --device cuda --out ../result_public_all
python replicate.py truth --device cuda --out ../result_truth_all
```

figures读取随包汇总重新生成图，不是重新拟合；generate从固定配方重新生成公开模拟数据，核对所有23个任务的基础列，不包含R留下的额外预处理列或CSV字节相同保证。demo是独立小型CPU教程，不对应论文表格。public才重拟合九项N=50和五项N=500模型，默认复用冻结R数值参照。truth重拟合九份N=300、四指标模拟中的30个候选模型。用`--select`可限制公开任务；不填写则运行该模式全部任务。GPU不可用时可改cpu，时间和随机搜索路径可能改变。

默认`--source-snapshot auto`按任务选择原始源码；当前开发版本的探索复测可显式追加`--source-snapshot current`，不要将其结果冒称历史源码复现。软件版本、实际源码哈希、设备和运行协议会记录。原稿计时硬件及依赖在ENVIRONMENT.json；固定依赖清单不是已跨平台验证的通用锁文件。

公开对照数据使用单独保留的generate_paper_data_frozen.py重建，来源及源码哈希见GENERATION_SOURCE.json。当前开发版generate_data.py新增了随机数调用，不能代替历史生成器；它仍随包保留，未被覆盖。数据生成seed与模型拟合seed是不同控制项，分别记录。

每项拟合后的ACCEPTANCE_REPORT.json检查conv=1、BIC及ARI；失败退出码与收敛状态分开。多指标linear/beta的旧R参照conv=2，明确排除，不计入严格通过。模拟所选K、ARI和各候选BIC分开报告；候选未收敛仍保留。新设备时间和内存只作描述，不要求等于原稿，不用缓存R秒数计算新设备配对加速比。

## 4. SICdb授权数据流程

原始表程序已独立打包，合成测试11项通过；真实原始库重建尚未运行，不能宣称其输出已匹配论文。需使用本人合法获取的SICdb 1.0.8，并保留本人授权环境中的原始冻结输入用于首次核对。不要向他人转交受限数据。

```powershell
python validation/benchmarks/sicdb_raw_pipeline/pipeline.py plan --raw-dir <授权原始目录> --out <新的受限输出目录>
python validation/benchmarks/sicdb_raw_pipeline/pipeline.py run --raw-dir <授权原始目录> --out <新的受限输出目录> --authorized-use
python validation/benchmarks/sicdb_raw_pipeline/audit_frozen.py --reference-dir <原论文冻结输入目录> --candidate-dir <重建输入目录> --report <新的核对JSON>
```

先查看plan的资源与磁盘预算，再决定何时运行真实重建；重建没有模型拟合或R调用。若输入核对失败，保留日志并排查配方，暂不启动模型，不把新的队列结果替换为论文旧结果。文件字节可能因Parquet/CSV写入器不同而改变；只有行键相同、所有四指标在1e-12容差下匹配且冻结参照哈希正确的审计报告，才可接受语义匹配。

通过输入核对后运行真实模型：

```powershell
python replicate.py sicdb --device cuda --authorized-sicdb --sicdb-input <全量parquet> --sicdb-subset50 <50住院CSV> --sicdb-subset300 <300住院CSV> --sicdb-audit-report <通过的核对JSON> --out <新的受限拟合输出>
```

原始冻结文件哈希完全一致时，可省略audit-report。此模式完成50住院双指标K=2–5两种起点策略、全量四指标K=2–5、配对Fast流程；CUDA时增加300住院三轮及全量一轮同起点CPU/GPU对照、固定参数似然/梯度比较。真实输出只能保留在受限环境，不上传公共代码包。

## 5. R与结果验收

默认任何模式不启动R。确需重算R，可在public或sicdb模式显式加`--with-r --rscript <Rscript路径>`；使用R 4.5.1、lcmm 2.2.2、单进程，分别保留日志和检查点。完整R任务可能很慢，建议首先使用公开冻结R参照核验Fast数值。全量R为1800秒预算实验；新设备可能完成，也可能超时，原稿的超时不是每台设备都必然发生的结果。

```powershell
python replicate.py compare --out <已有运行目录> --select n50_lcmm_linear
```

自动报告主要数值容差为绝对BIC差≤0.001、ARI与1相差≤1e-12、严格conv=1。compare只读已有结果，不拟合；生成新的带时间戳报告，保留旧报告。真实分类与原模型的一致性需在本人授权环境另行核查，不用聚合BIC声称已经复现每个住院标签。

## 6. 日志、中断与提交条件

每次输出必须为新目录，已有目录不会覆盖。任务日志在jobs/任务名下：stdout.log、stderr.log、resources.jsonl、status.json。拟合起点和已完成模型另存。默认进程树RSS上限3GiB、可用RAM低于1GiB停止；可显式调整--max-rss-gib，但先核对设备资源。超时、报错、取消均保留此前文件。未完成的原生R调用不承诺有可恢复模型，已完成调用的状态会保留；复跑用新目录，不自动跳过失败任务。

先前耗时估算在PRIOR_EXECUTION_ACCOUNTING.json，不是本次实测。首次仅跑校验、安装及一个小案例，再扩大规模。全部任务合计耗时、真实预处理临时磁盘以及新CPU环境峰值尚未实测，不能提前保证一小时全部完成。

完整验收应覆盖：新环境安装；公开数值对照；九份模拟所选K和候选诊断；真实原始表与冻结输入核对；真实模型数值及同起点设备比较；R（仅在需要重新测量软件间速度时启用）。任何部分未跑均标注“未验证”，不记作通过。之后再根据中文审读意见确定英文正文和最终投稿包。
