# SICdb 1.0.8 → FastLCMM 计算基准输入（独立程序）

交付状态：2026-11-21已完成授权SICdb 1.0.8原始库重建。全量输入（6,017次住院、237,249行）及50/300次住院子集的ID、时点和全部解析数值均与冻结论文输入逐值相等；文件序列化哈希不同。实测371.948秒，进程RSS峰值1,200.49 MiB，17项合成及校验测试通过。汇总证据见real_validation_20261121.json。运行只生成数据，不导入 FastLCMM、不拟合、不运行 R。程序只依赖本目录及 requirements.txt 的三个通用库，无须安装 sicdb-derived、使用它的派生目录、数据库或个人路径。

该程序服务于第一篇 JSS 软件方法论文的固定计算负载复现。历史规则是计算负载配方，不作为新临床入组建议。旧面板脚本没有 Git 历史；候选规则与冻结面板的证据及缺口见 [SPEC_AND_EVIDENCE.md](SPEC_AND_EVIDENCE.md)。三个冻结输入哈希、N/L/M、子集与完整输入的数值关系已经只读核对通过。

## 每位使用者独立取得授权

从 [PhysioNet SICdb 1.0.8](https://physionet.org/content/sicdb/1.0.8/) 获取自己的数据访问权限，完成认证、规定培训、研究批准并接受 [该版本 DUA](https://physionet.org/content/sicdb/view-dua/1.0.8/)。代码不提供下载、登录、账号密码保存或访问共享。`--authorized-use` 是运行者对本人已满足要求的确认，不授予或替代访问权限。

## 入口

推荐 Python 3.11–3.13。以下命令从**本独立目录**运行，先安装通用依赖：

```powershell
python -m pip install -r requirements.txt
python -m unittest test_pipeline -v
```

先执行只读预检：只读取各表表头、文件大小及可用资源，不扫描真实表记录，不生成患者级输出。

```powershell
python pipeline.py plan --raw-dir "<YOUR_AUTHORIZED_SICDB_1_0_8_DIRECTORY>" --out "<PRIVATE_NEW_RUN_DIRECTORY>"
```

完成本人的授权及本机运行安排后，手动执行实际重建：

```powershell
python pipeline.py run --raw-dir "<YOUR_AUTHORIZED_SICDB_1_0_8_DIRECTORY>" --out "<PRIVATE_NEW_RUN_DIRECTORY>" --authorized-use
```

`--out` 必须为新目录，位于 Git 仓库之外，或本程序 `.gitignore` 覆盖的 `local/` 下；与原始目录不能重叠。程序不自动开始真实处理。发布前必须以明确源代码清单打包，不能直接压缩整个工作目录。

默认配置为 DuckDB 缓冲预算 1 GiB、进程 RSS 2 GiB、1线程、溢写8 GiB、整个工作区16 GiB、保留磁盘2 GiB、单阶段最多5,000万输出行、单次运行最多2小时。使用 `--config <JSON>` 指定调整后的完整配置；配置变化必须新建运行目录，不能沿用旧断点。上述本机实测时间不作为其他设备的耗时承诺。输出保留所有阶段以便追溯，因此16 GiB是所有产物、部分文件、日志和溢写的共同上限。不是最终输出大小承诺。

按 `Ctrl+C`、发送 SIGTERM 或在输出目录创建单个 `CANCEL` 文件安全取消。程序不会主动删除用户文件、部分文件或日志。再次运行同一命令加 `--resume` 可复用完成且校验通过的阶段；使用CANCEL取消后需手动删除该**单个明确路径**标记，或换新目录。未完成阶段从阶段起点重跑，不进行压缩CSV字节级续读。见 [VALIDATION.md](VALIDATION.md) 的边界与故障处理。

## 冻结输入核对

授权复现者可以只持有自行下载的原始表，无须取得作者冻结的患者记录。
程序按ID/Time排序、固定列顺序和小端float64表示计算数值摘要，
与随程序提供的既有冻结摘要严格比较。三个输入均匹配后可产生供拟合入口使用的验收报告：

```powershell
python audit_frozen.py --canonical-only --candidate-dir "<PRIVATE_NEW_RUN_DIRECTORY>" --report "<NEW_AGGREGATE_REPORT_JSON>"
```

本机实库重建已通过该模式，并通过原有全量、50/300子集的拟合输入保护；
见canonical_validation_20261121.json。该模式不读取作者冻结文件，不以规模相同替代数值核验。
文件序列化SHA与数值摘要分别记录；严格摘要不匹配时不得将其报告为已通过。

若已经合法持有冻结输入，还可用直接逐值比较模式：

```powershell
python audit_frozen.py --reference-dir "<AUTHORIZED_FROZEN_INPUT_DIRECTORY>" --candidate-dir "<PRIVATE_NEW_RUN_DIRECTORY>" --report "<NEW_AGGREGATE_REPORT_JSON>"
```

该核对最多读每文件50万行，检查文件哈希、N/L/M、排序后ID/Time集合及四指标数值，数值容差为绝对与相对各 `1e-12`。报告不导出ID、时间序列或患者行。只有返回码0且 `candidate_matches_all_computational_inputs=true` 时，才可声明计算输入在报告容差内相等；字节哈希相等单独报告。不同Parquet写入版本、少量附加列或CSV浮点格式会改变文件字节哈希。

没有冻结输入的使用者可以独立重建候选，但规模相等本身不能证明旧结果复现。缺少旧规则或出现差异时，请保留日志和候选文件、记录差异，不改论文冻结结果。

## 输出与发布

最终输入：`fastlcmm_primary_0_72h_min12.parquet`、`reference_subset_n50.csv`、`reference_subset_n300.csv`，均只有 ID、Time、四个未标准化指标。50和300子集使用**各自独立重置**的 NumPy RandomState(20260702) 从完整输入排序后的住院ID无放回抽样，保留选中住院的全部行，再按ID/Time排序。

分析端使用 Time01=Time/72，并在**每份输入内部**按均值和样本标准差（ddof=1）重新标准化；不要沿用完整输入的尺度标准化子集。程序没有修改冻结输入或论文分析结果。

运行目录中的源表摘取、全部Parquet/CSV、断点、清单和日志按受限本地数据处理，不能纳入公开仓库或投稿包。公开范围仅限源代码、配置、说明和经审阅的汇总证据。`package_program.py --out <NEW_ZIP_PATH>` 按明确白名单构建独立代码包并禁止覆盖；它不会包含 local/、真实数据、个人路径或账号信息。提交包的整合由其他会话负责，本任务未修改该包或论文目录。

历史实库运行记录绑定的原验收器代码保存在audit_frozen_precanonical_20261121.py，供源码追溯；默认使用audit_frozen.py的新入口。原始读取、入组和转换代码未改，原始处理程序从验收器仅导入未变化的指标名常量。


## 2026-11-22日志修复后复核

状态写入增加短暂Windows文件锁的有界重试；旧日志及失败.partial均保留。当前完整程序又从授权原始表执行24阶段，耗时360.692秒，输入数量及数值摘要全部一致，当前执行代码哈希也逐一匹配。最新证据为real_validation_20261122.json和canonical_validation_20261122.json。原11月21日核验报告保留为历史记录。
