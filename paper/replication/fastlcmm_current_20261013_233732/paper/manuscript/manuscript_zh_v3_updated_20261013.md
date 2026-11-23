# FastLCMM：面向密集纵向数据的潜在类别混合模型 Python 软件与 GPU 加速

英文题目：FastLCMM: GPU-Accelerated Latent Class Mixed Models in Python

## 摘要

潜在类别混合模型能够联合描述群体间轨迹异质性与个体内重复测量相关性，但密集、多指标数据的似然计算与多初值搜索增加了模型比较和反复拟合的成本。本文介绍 FastLCMM，一款基于 Python 和 PyTorch、支持 CPU 与 GPU 的统计软件。软件通过连续随机效应解析边际化、共同随机截距协方差精确聚合和自动微分保留所支持模型的边际似然目标，并提供收敛优先的候选选择、总似然梯度检查、观测信息诊断及可选的替代局部解保留。冻结实现的八项小样本连续模型和五项 500 分析单位的两类别模型与收敛的 R lcmm 参照分类完全一致，绝对 BIC 差均小于 0.001；其同期双指标对照的软件流程时间比为 16.20 和 21.72。九份隐藏生成标签的四指标模拟中，30 个候选均通过独立数值审计，预设网格选出的九个模型均恢复生成类别数且 ARI=1。当前实现进一步完成 18 项完整拟合及保存状态审计。在 6,017 次 ICU 住院、237,249 行小时级四指标输入上，两至五类别的顺序拟合分别耗时 179–670 秒，包含一次一类初始化的整条拟合链约为 25.9 分钟；进程树 RSS 峰值约 1.87 GiB，PyTorch GPU 分配峰值约 104–154 MiB。既有同输入 R 任务在 30 分钟预算内未完成一类初始化。相同 FastLCMM 实现、相同起点的冻结设备对照在全量任务上获得 2.31 倍 GPU 加速，小任务中 CPU 更快。上述证据支持 FastLCMM 在已验证连续模型范围内提高计算可用性，同时保留不同源码快照、局部最优及受限数据复现的明确边界。

关键词：潜在类别混合模型；纵向数据；统计软件；GPU；Python；可复现计算。

## 1 引言

潜在类别混合模型（latent class mixed model，LCMM）将群体间轨迹差异和个体内重复测量相关性纳入同一概率模型，是分析异质纵向数据的重要工具（Verbeke 和 Lesaffre，1996；Muthén 和 Shedden，1999；Proust-Lima、Philipps 和 Liquet，2017）。R 软件包 lcmm 提供单指标、多指标潜在过程及联合模型，是该领域成熟的参考实现。潜在类别估计需要反复计算分析单位级边际似然，并在多个初值和类别数之间搜索。随着观测行数、指标数和候选模型数量增长，能够表达的统计问题与能够实际完成的计算之间出现差距。

这种差距在高分辨率纵向数据库中尤其明显。SICdb 提供密集的 ICU 纵向记录，相关研究已利用血压或血管活性药物轨迹开展分析（Rodemund 等，2024a，2024b；Ding 等，2025；Su 等，2026）。计算负载不能仅由受试者数量概括：相同分析单位数下，更密集的重复测量、更复杂的指标链接及多初值搜索均会增加成本。本文采用小时级输入，按住院次数、实际纵向行数、指标数和类别数描述计算负载。

改善这一计算过程需要同时保持统计目标和数值质量。纵向 k-means、轨迹距离聚类及其统一接口适合各自的问题，但通常不估计 LCMM 的边际似然（Genolini 和 Falissard，2010；van der Nest 等，2020；den Teuling、Pauws 和 van den Heuvel，2026；den Teuling、Pauws 和 van den Heuvel，2025）。混合模型又存在局部最优、分布假设敏感性及类别数不确定性，单次快速拟合不能替代收敛诊断和多初值检查（Bauer 和 Curran，2003；Hipp 和 Bauer，2006；Nylund、Asparouhov 和 Muthén，2007；van de Schoot 等，2017）。近期异方差潜类别轨迹模型、深度混合线性混合模型和识别研究继续扩展建模能力（Den Teuling 等，2025；Kock、Klein 和 Nott，2025；Xiao、Rabe-Hesketh 和 Skrondal，2025）；本文关注已有连续 LCMM 的实现与计算效率。

统计软件的发展提供了可复用的技术基础。lme4 将模型构造、目标函数、优化和结果解释组织为独立模块（Bates 等，2015）；TMB 和 tramME 借助自动微分提高随机效应模型的计算效率（Kristensen 等，2016；Tamási，2025）。2026 年 JSS 的分布式混合模型软件工作在既有采样算法基础上提供 CPU/GPU 实现、统一接口和性能证据（Dinari 等，2026）。这些软件的模型与 LCMM 不同，但说明计算实现、可使用性与扩大可分析规模具有独立价值。

FastLCMM 是基于 PyTorch 的 Python 实现（Paszke 等，2019；Margossian，2019）。其贡献包括：将支持的连续模型组织为保持边际似然目标的张量计算；对共同随机截距模型使用精确聚合，避免逐分析单位构建大型稠密协方差；提供 CPU/CUDA 共用公式接口、双精度优化及多初值诊断。本文依次说明模型与计算机制、用户操作、参考实现一致性、已知类别恢复、真实数据性能和复现材料。验证分为跨软件比较和 FastLCMM 内部设备比较，以分别回答替代实现是否准确、是否高效以及 GPU 本身带来多少收益。

## 2 模型、实现与软件使用

### 2.1 模型及验证范围


FastLCMM 提供三个主要入口：`hlme()` 用于 Gaussian 单指标潜在类别混合模型；`lcmm()` 用于带结果链接函数的单指标潜在过程模型；`multlcmm()` 用于多指标共同潜在过程模型。软件接口包括 linear、beta、I-spline 和 ordinal thresholds。本文主要结论限定于 Gaussian 和多指标连续结果；thresholds 不纳入已完成的数值参照，多指标 beta 另设完整拟合及条件性审计。

设分析单位 $i$ 属于潜在类别 $g$，其潜在纵向过程写为

$$
\Lambda_{ig}(t)=X_i(t)\beta_g+Z_i(t)b_i,
$$

其中 $\beta_g$ 为类别特异固定效应，$b_i$ 为服从多元正态分布的分析单位随机效应，$\pi_g$ 为类别概率。对多指标模型，各观测指标通过指标特异的单调链接映射至共同潜在过程尺度。分析单位（受试者或一次 ICU 住院）的似然通过对随机效应积分并对潜在类别求和获得；后验类别概率由拟合后的类别特异分析单位似然与 $\pi_g$ 计算。

对分析单位 $i$ 的第 $m$ 个指标及第 $j$ 次测量，FastLCMM 使用指标特异链接 $h_m(\cdot)$ 将观测结果映射到共同潜在尺度：

$$
h_m(Y_{imj})=\Lambda_{ig}(t_{imj})+\epsilon_{imj},\qquad \epsilon_{imj}\sim N(0,\sigma_m^2).
$$

设 $f_m(\cdot)$ 为给定类别和随机效应后的指标密度，则分析单位级边际似然为

$$
L_i(\theta)=\sum_{g=1}^{K}\pi_{ig}\int \left\{\prod_{m=1}^{M}\prod_{j=1}^{n_{im}} f_m\!\left(Y_{imj}\mid b_i,g;\theta\right)\right\}\phi(b_i;0,D_g)\,db_i,
$$

总 logLik 为 $\ell(\theta)=\sum_i\log L_i(\theta)$。后验类别概率按 $\Pr(c_i=g\mid Y_i)=L_{ig}/\sum_hL_{ih}$ 计算，其中 $L_{ig}$ 已包含类别先验。单指标和多指标连续模型均优化该 likelihood-based 目标，而不是先提取轨迹特征再执行距离聚类。

共同潜在过程通过固定第一类潜在截距及共享随机截距方差进行识别。正残差尺度和链接尺度在对数尺度优化，随机效应协方差采用 Cholesky 参数化，I-spline 增量和 threshold 间距通过平方变换保持单调与有序。输出时再转换回可解释参数尺度。对单指标 Gaussian 模型，固定效应、随机效应方差及类别先验按其模型结构识别；上述潜在截距和单位随机方差约束针对共同潜在过程模型。


| 入口 | 统计用途 | 本文已验证的主要范围 | 边界 |
| --- | --- | --- | --- |
| hlme | 单指标 Gaussian 潜类别混合模型 | 随机截距、随机斜率、类别先验协变量的 K=2 参照 | 不代表 R lcmm 全部协方差功能 |
| lcmm | 单指标潜在过程模型 | linear、beta、I-spline 的 K=2 参照 | ordinal 不纳入本文已验证结论 |
| multlcmm | 多指标共同潜在过程模型 | 共享随机截距，linear 与 linear/I-spline | linear–beta 完整拟合已审计，但难例局部信息较弱；联合生存模型未实现 |

表1：软件入口及本文的验证边界。功能存在不等同于所有设置均已完成数值验证；多指标共同潜在过程的类别先验协变量、BM/AR残差相关及生存过程未纳入实现。

### 2.2 似然计算与优化

连续结果经链接函数变换后，在给定类别下具有 Gaussian 随机效应结构。FastLCMM 解析积分随机效应，并保留链接 Jacobian；单指标与多指标共同潜在过程由同一分析单位级混合似然原则组织。PyTorch 提供张量计算与反向自动微分，标识映射、设计矩阵和链接元数据在拟合前准备。随机截距路径使用索引聚合，更一般的随机效应结构使用协方差构造与 Cholesky 求解。ordinal 接口采用数值积分，不属于下述精确 Gaussian 聚合的证明范围。

#### 2.2.1 共同随机截距的精确聚合

四指标主分析采用线性链接、一个方差固定为 1 的共同随机截距和不含协变量的类别先验。设分析单位 $i$ 有 $n_i$ 行完整指标记录，指标数为 $M$，残差为 $r_{ijmg}=h_m(y_{ijm})-x_{ij}^{T}\beta_g$。其堆叠协方差为 $V_i=S_i+\mathbf1\mathbf1^T$，$S_i$ 的对角元为相应指标残差方差 $\sigma_m^2$。定义

$$
a_i=\sum_{jm}\sigma_m^{-2},\qquad
b_{ig}=\sum_{jm}r_{ijmg}\sigma_m^{-2},\qquad
c_{ig}=\sum_{jm}r_{ijmg}^{2}\sigma_m^{-2}.
$$

行列式引理和 Woodbury 恒等式给出

$$
\log|V_i|=n_i\sum_m\log\sigma_m^2+\log(1+a_i),\qquad
r_{ig}^{T}V_i^{-1}r_{ig}=c_{ig}-\frac{b_{ig}^{2}}{1+a_i}.
$$

因此，类别条件边际对数密度为

$$
\ell_{ig}=-\frac12\left[n_iM\log(2\pi)+\log|V_i|+c_{ig}-\frac{b_{ig}^{2}}{1+a_i}\right]
+\sum_{jm}\log|h'_m(y_{ijm})|,
$$

总目标为 $\ell(\theta)=\sum_i\operatorname{logsumexp}_g(\log\pi_g+\ell_{ig})$。链接和 Jacobian 在类别间共享；残差加权和及平方和以分析单位索引 scatter 聚合。该重排保持给定模型的 Gaussian 边际似然，不以忽略随机效应或更换聚类目标换取速度。

令 $L=\sum_i n_i$ 为实际纵向行数，$d$ 为时间设计列数。一次目标评估的主要操作量为链接变换成本加 $O(KL(M+d)+NK)$，无需逐单位建立 $n_iM$ 阶稠密协方差。直接稠密分解的 $\sum_i O((n_iM)^3)$ 只用于解释重排的结构优势，不描述 R lcmm 的实际内部算法，也不代表完整优化的实测时间增长率。参数相关的加权聚合仍需随每次目标评估更新。

#### 2.2.2 多初值搜索与诊断

使用者先拟合较低类别数模型，再将其拟合结果作为较高类别数模型的初始值。参数 `B` 接收这一已有结果对象；它不代表另一个算法，也不包含来自参照软件的参数。多指标初值可利用轨迹聚类、残差分位数、时间斜率、链接尺度均值和随机扰动形成不同候选。默认候选选择优先考虑通过收敛判据的有限似然解，在该集合内选择最高似然；如果只有未收敛候选，则明确标记回退状态。平均后验类别比例的 1% 阈值默认用于警告，只有使用者显式选择过滤策略时才限制候选资格。每个起点记录初值来源、初始与最终 logLik、迭代数、类别比例和失败原因。

默认 `search_branches=1` 沿较低类别数模型搜索；可选 `search_branches=2` 额外保留一个通过数值检查、且后验分区不同的局部解，用于后续类别扩展。已有替代解时，总起点数 `rep` 在两条来源间分配，不额外增加优化调用数；未发现替代解时仍执行原有来源的搜索。精确重复的混合成分属于不可识别状态，不作为可接受的扩展终点。保存状态绑定输入、预处理和模型设置，跨类别复用前检查兼容性。该选项用于减少对单个局部解的依赖，不保证找到全局最优。

优化采用自动微分、分阶段搜索与双精度末端精修，末端接受规则同时检查目标、总似然梯度与可识别参数上的观测信息。连续路径的严格审计要求最大绝对总 score 不超过 $10^{-4}$，并检查未添加阻尼的信息矩阵。尺度跨度较大时，按正对角合同变换检查原信息矩阵的惯性，避免仅因参数单位不同误判；该变换不向信息矩阵添加正则项。保存的模型状态另行复算 logLik、BIC、后验分类和梯度，不能仅依据日志中的收敛码验收。正定检查不等同于已完成标准误或置信区间覆盖验证。

内部目标可以按分析单位数缩放，报告的 logLik 与 score 则对应总似然。`conv=1` 表示达到相应实现的收敛要求，不证明全局最优。四指标二次时间模型具有 $4K+10$ 个自由参数，K=2–5 分别为 18、22、26、30。`rep` 为起点数，`maxiter` 为外层预算；初始化、优化器内部步骤与最终精修另有成本。两软件同名预算不代表相同工作量。跨设备严格比较重放保存的初始参数向量。

![图1](../figures/validation_20261013/figure1_workflow.png)

图1：FastLCMM的概率模型与计算流程。重复测量进入含类别特异轨迹及随机效应的模型，经参数变换、边际似然与多初值优化产生分类和诊断；CPU/CUDA共享统计目标，严格设备比较重放实际起点。已验证功能的边界对应表1。

### 2.3 软件安装与使用

#### 2.3.1 安装、输入和设备选择

FastLCMM 的完整源代码、使用说明及复现程序随稿提供，软件包名称为 `fast-lcmm`，导入名称为 `fast_lcmm`。软件要求 Python 3.11 或更高版本，依赖 NumPy、pandas、SciPy、scikit-learn、patsy、matplotlib 和 PyTorch。CPU 拟合无需 R；CUDA 拟合需与本机驱动匹配的 PyTorch 环境。解压完整代码包后，在其根目录安装；各实验的固定源码版本与依赖记录由复现清单指定。

```text
python -m pip install -e .
```

输入为 pandas 长格式数据表，每行代表一次观测，至少包含分析单位标识、时间和结果列。`fixed` 描述结果及时间效应，`mixture` 指定类别特异项，`random` 指定随机效应，`subject` 指定相关观测的分组标识。`ng` 表示类别数，`device="cpu"` 或 `"cuda"` 选择执行设备；`dtype="float64"` 显式选择双精度。设备和软件版本随结果记录，而不由使用者仅凭请求参数推定实际执行设备。

#### 2.3.2 单指标入门例

内置生成器提供公开可再生的数据，下面生成 50 个分析单位、每单位 10 次测量。真实标签在拟合前移除，先拟合一类模型，再将该结果传给 `B`，作为两类模型的初始值。该例用于说明接口，其输入不同于第3节冻结验证数据，不能将验证表中的数值当作本例运行输出。

```python
from fast_lcmm import hlme, simulate_lcmm, summarytable

data = simulate_lcmm(
    n_subjects=50, n_timepoints=10, n_classes=2, seed=42
).drop(columns=["true_class"])

m1 = hlme(
    data=data, fixed="Y ~ Time", subject="ID", ng=1,
    random="~ 1", rep=1, maxiter=100,
    device="cpu", dtype="float64", seed=13, verbose=False
)
m2 = hlme(
    data=data, fixed="Y ~ Time", subject="ID", ng=2,
    mixture="~ Time", random="~ 1", B=m1,
    rep=5, maxiter=100, device="cpu", dtype="float64",
    seed=13, verbose=False
)
comparison = summarytable(m1, m2)
posterior = m2.pprob
diagnostics = m2.rep_diagnostics
```

`summarytable()` 汇总 logLik、收敛标志、自由参数个数、AIC、BIC 和分类信息；`pprob` 给出分析单位级后验类别概率；`rep_diagnostics` 用于检查起点差异与失败。类别编号本身可置换，比较分类时应使用 ARI 或对齐后的标签，不能直接比较编号。

#### 2.3.3 多指标共同潜在过程例

多指标输入仍是同一种长格式表。以下示例从表中的四个结果列构造模型：`ID` 标识分析单位，`time_hours` 是自观察起点起算的小时数，`Y1`–`Y4` 是已按分析方案变换和标准化的四项结果。表对象统一命名为 `longitudinal_data`。为改善二次时间项的数值尺度，另建 `time_scaled=time_hours/72`；这个列名只是示例变量，软件不要求特定时间列名。

```python
from fast_lcmm import multlcmm

longitudinal_data = longitudinal_data.copy()
longitudinal_data["time_scaled"] = (
    longitudinal_data["time_hours"] / 72.0
)
settings = dict(
    data=longitudinal_data,
    fixed="Y1 + Y2 + Y3 + Y4 ~ time_scaled + I(time_scaled^2)",
    subject="ID", random="~ 1", link=["linear"] * 4,
    device="cpu", dtype="float64", seed=20260703,
    verbose=False
)
one_class = multlcmm(ng=1, rep=1, maxiter=80, **settings)
two_classes = multlcmm(
    ng=2, mixture="~ time_scaled + I(time_scaled^2)",
    B=one_class, rep=20, maxiter=50, **settings
)
two_classes.summary()
posterior = two_classes.pprob
diagnostics = two_classes.rep_diagnostics
```

此例在普通 CPU 上说明公式接口；有兼容 CUDA 环境时可将 `device` 改为 `"cuda"`。`longitudinal_data` 是用户准备的数据表，不会自动下载研究数据库。完整代码包另附可公开生成的四指标示例，使读者能够从生成输入开始运行。类别数比较需逐模型保留收敛、BIC、类别比例和分类不确定性；采用替代局部解保留时应显式指定 `search_branches=2`。

### 2.4 数值参照和计时设计

数值参照固定输入、模型规格及分析单位定义，比较收敛标志、logLik/BIC 差、ARI 和最优标签映射后的分类一致率（Hubert 和 Arabie，1985）。预设严格验收要求两端各自 `conv=1`、ARI=1、对齐一致率=1 且绝对 BIC 差不超过 1；实际误差和通过数量在结果节报告。参照软件未收敛时，其输出不计为合格优化终点。不同批次使用对应的源码快照，末端精修集成后的完整搜索与当前实现的端到端审计分别列示，每组实验绑定相应源码快照。

小样本合成参照包含 N=50、L=1,177、K=2 的九项连续模型；其中三项 HLME、三项单指标链接模型及三项双指标模型。中规模完整 API 参照包含 N=500、K=2 的五项链接组合，使用归档 R 的数值结果。另在同一计算会话重新获得三组单工作进程 R 结果：500 人单指标、500 人双指标和 50 次 ICU 住院双指标。三组均固定输入与模型，R 的一类初始化/候选试搜/最终优化预算为 100/10/100，候选数分别为 50、50、5；R 的 convB、convL、convG 均为 $10^{-4}$。外层搜索顺序执行原生模型调用并增量保存，仅在内存保留当前最佳候选。

跨软件时间以包含 K=1 初始化、候选搜索、最终优化及持久化的模型流程为单位，排除进程启动和输入整理；历史仅有 mixture 时间的记录另列。三组同期比较控制了输入、模型和机器，随机向量、优化器及实际迭代工作仍不同，因此时间比衡量该协议的整体软件流程。不能将其归结为 GPU 单独收益。

### 2.5 已知类别的模拟设计

九份四指标生成数据覆盖真实 K=2、3、4，每个 K 三个生成 seed，N=300，12 个计划时间点，实际 L=3,511–3,541。生成器包含类别特异二次时间轨迹、随机截距、轻度个体斜率差异、指标特异载荷/漂移和观测误差；该 clean 设计用于检查明确类别结构的恢复，不是困难混合或完全模型正确设定的全面模拟。拟合前删除真值列，拟合后按 ID 对齐评估。

真实 K=2/3 的候选网格为 K=2–4，真实 K=4 的网格为 K=2–5；K=1 不在归档网格中。每个候选均采用 GPU 双精度、`random_minit`、10 个起点、外层预算20及一类初始化预算30。先按完整候选网格最小 BIC 选择模型，再检验生成类别恢复；所有未选候选和失败记录保留。BIC 的候选网格依赖性及类别枚举不确定性纳入解释（Nylund、Asparouhov 和 Muthén，2007；Depaoli 等，2026a；Depaoli 等，2026b）。

### 2.6 真实数据与有界规模比较

真实计算输入为 2026-07-02 导出的 SICdb 衍生小时级数据，6,017 个标识对应 ICU 住院次数，不等同于唯一患者人数。归档选择规则采用 septic-shock proxy，并要求每次住院至少12行四指标完整数据。实际共237,249行，每次住院中位30行、四分位范围26–53、范围12–72。四指标为 ln(lactate)、ln(creatinine)、−platelets、−P/F ratio，按冻结输入的样本均值和标准差标准化，时间采用 Time/72。948,996 个结果数值共享住院内相关性，不作为独立样本计数。

该输入用于评价真实纵向数组的计算负载，使用原冻结版本的筛选、变量构造和时间窗。本文评价模型计算、数值一致性及资源可执行性，不以此设计验证临床分型有效性。所有结果使用相同的冻结计算输入。输入校验值记录于随稿复现清单。数据来源、变量构造和归档筛选规则随复现说明提供；模型采用二次时间、一个随机截距和四个线性链接。

小规模真实比较使用同一冻结数据的50次住院、1,872行和两个指标，评价 K=2–5。当前全量 FastLCMM 搜索先拟合 K=1（初始化预算80），再按 K=2–5 顺序扩展，每 K 20个起点、外层预算50，启用替代解保留；每一步显式使用前一步已保存的模型。全量同期 R 任务目标为 K=2，一类初始化100，20个候选各试搜10，最佳候选最终优化100；采用1,800秒总上限、任务进程树RSS上限3GiB、系统可用内存低于1GiB停止，并每0.5秒记录资源。配对 FastLCMM 采用20个 R-inspired 起点、外层预算50、一类初始化100。这与全量默认多样化起点搜索是不同协议，分别报告。预算内未返回的 R 调用仅作为右删失的时间结果，不代入完成拟合加速比。

### 2.7 设备比较、统计指标和运行环境

设备实验的 CPU 与 GPU 均运行 FastLCMM。控制输入、双精度、K=1 基础模型和实际保存的起点向量，比较搜索时间、BIC 和分类。300次住院任务进行了三对交替顺序计时；全量任务进行一对 CPU 后 GPU 计时。两组均为 K=2、五起点、外层预算50，时间含搜索、精修和检查点，排除共用 K=1 与输入准备。固定参数实验另外测量同一参数下的前向似然及梯度，各预热三次、测量20次。

BIC 为 $-2\ell(\hat{\theta})+p\log N$，其中 $p$ 为自由参数个数、$N$ 为分析单位数（Schwarz，1978）。时间以秒报告，单次任务不附重复实验置信区间；有重复的设备实验报告中位数。进程内存为任务进程树采样 RSS，GPU 内存为 PyTorch allocated 峰值，不包括驱动及其他进程占用。

运行机器采用 Intel Core i7-14650HX、NVIDIA GeForce RTX 5060 Laptop GPU、约15.6GiB可见RAM；Python 3.11.14、PyTorch 2.11.0+cu130、CUDA 13.0。参照为 R 4.5.1 与 lcmm 2.2.2。同期 R 为一个工作进程，FastLCMM CPU 设备实验采用16线程。各端均记录起点、有效预算、计时边界及源码；不同软件的收敛码和迭代预算按其实际含义解释。

| 任务 | N | L | M | K | 起点与预算 | 目的 |
| --- | --- | --- | --- | --- | --- | --- |
| 小合成参照 | 50 | 1,177 | 1/2 | 2 | 5起点/外层50 | 与归档R数值对照 |
| 集成后API参照 | 500 | 11,752/11,766 | 1/2 | 2 | 50起点/外层10，精修另记 | 五项完整搜索与归档R |
| 同期R合成计时 | 500 | 11,752/11,766 | 1/2 | 2 | 50起点；R初始化100/试搜10/最终100 | 单指标与双指标整体软件性能 |
| 已知类别模拟 | 每份300 | 3,511–3,541 | 4 | 真2/3/4 | 候选2–4或2–5，10起点/外层20 | 预设网格恢复 |
| 真实小规模 | 50次住院 | 1,872 | 2 | 2–5 | K2历史配对；K3–5为5/10及20/50 | 软件性能与搜索质量 |
| 全量同期预算 | 6,017次住院 | 237,249 | 4 | 目标2 | R总上限1,800秒；Fast20起点/外层50 | 同输入时间预算可执行性 |
| 当前全量顺序搜索 | 6,017次住院 | 237,249 | 4 | 1→2→3→4→5 | K1为1起点/80；其后20起点/50 | 完整API及独立审计 |
| 内部设备搜索 | 300/6,017次住院 | 11,433/237,249 | 4 | 2 | 同五起点/外层50；共用K1 | Fast CPU与Fast GPU |

表2：实验规模与协议概要。小合成及同期 R 计时绑定 2026-10-05 的冻结实现，模拟绑定 2026-10-12 的完整网格快照，当前全量与非线性审计绑定 2026-10-13 源码。N为独立分析单位数，L为实际纵向行数，M为指标数，K为候选类别数；所有组保留一类初始化、最终优化和计时边界。预算数字不是两种求解器相同计算量的证明。

## 3 验证与性能

### 3.1 R lcmm 与 FastLCMM 的数值一致性

冻结实现的九项小样本连续场景中，八项同时达到两端收敛、ARI=1 及对齐分类完全一致，绝对 BIC 差均小于 0.001（表3）。这组实验包含三项 Gaussian 单指标模型、三项单指标链接模型和两项合格双指标组合。第九项 linear–beta 的归档 R 输出为 `conv=2`，不计入严格一致性验收。针对同一输入的当前完整拟合取得 BIC=4,976.290，旧 R 输出为 4,977.098，差为 −0.808；当前最大绝对总 score 为 $7.90\times10^{-6}$。R 未收敛且当前局部信息较弱，因此该项仅作为条件性优化诊断，不计入严格参照通过数量。

| 模型 | M | R/Fast conv | ΔBIC | ARI_R | 验收 |
| --- | --- | --- | --- | --- | --- |
| HLME随机截距 | 1 | 1/1 | -0.000033 | 1.000 | 通过 |
| HLME随机斜率 | 1 | 1/1 | -0.000032 | 1.000 | 通过 |
| HLME类别先验协变量 | 1 | 1/1 | -0.000033 | 1.000 | 通过 |
| 单指标linear | 1 | 1/1 | -0.000033 | 1.000 | 通过 |
| 单指标beta | 1 | 1/1 | -0.000589 | 1.000 | 通过 |
| 单指标I-spline | 1 | 1/1 | -0.000033 | 1.000 | 通过 |
| 双指标linear–linear | 2 | 1/1 | -0.000066 | 1.000 | 通过 |
| 双指标linear–I-spline | 2 | 1/1 | -0.000066 | 1.000 | 通过 |
| 双指标linear–beta（当前诊断） | 2 | 2/1 | −0.808335 | 不作验收 | R未收敛 |

表3：小样本连续模型参照。八项合格行均 N=50、L=1,177、K=2，采用冻结 GPU 实现、5 起点/外层50；最后一行单独报告当前 CPU 实现的 5 起点/80 诊断，输入与 R 相同，搜索预算不同。ΔBIC=Fast−R。最后一行不属于合格 R 终点比较。

![图2](../figures/validation_20261013/figure2_continuous_reference.png)

图2：八项合格连续模型的 BIC 差及多指标 beta 的单独诊断。a 仅显示冻结实现与收敛 R 终点的差；b 显示同一 beta 输入的当前 Fast 相对未收敛 R 的 BIC 差，R 用空心符号标识。图中不合并不同实现的计时，也不将 b 计入数值一致性通过数量。

末端精修集成后的五项 N=500、K=2 完整 API 搜索均达到 `conv=1`，与归档 R 分类完全一致，绝对 BIC 差为 0.000327–0.000706（表4）。这些记录使用正常公共拟合流程，包括初始化、候选搜索和自动精修，绑定该次试验的源码快照。

| 模型 | L | M | Fast秒 | Fast conv | ΔBIC | ARI_R |
| --- | --- | --- | --- | --- | --- | --- |
| 单指标linear | 11,752 | 1 | 83.93 | 1 | −0.000327 | 1.000 |
| 单指标beta | 11,752 | 1 | 186.88 | 1 | −0.000706 | 1.000 |
| 单指标I-spline | 11,752 | 1 | 107.87 | 1 | −0.000327 | 1.000 |
| 双指标linear–I-spline | 11,766 | 2 | 142.11 | 1 | −0.000655 | 1.000 |
| 双指标linear–linear | 11,766 | 2 | 81.75 | 1 | −0.000655 | 1.000 |

表4：冻结实现的中规模完整 API 验证。全部 N=500、K=2、50 起点/外层10、GPU float64、seed=13。Fast 时间包含一类初始化、搜索、精修及状态持久化；R 数值来自收敛的冻结参照。该表没有重新计时当前实现。

三组同期 R 对照提供相同输入和模型下的整体软件性能证据（表5）。500 分析单位单指标的 R/Fast 流程时间比为 1.42，双指标为 21.72；50 次住院的双指标为 16.20。三组两端均收敛、ARI=1、绝对 BIC 差小于 0.001。收益依赖模型结构，这些流程时间比同时包含实现、求解器和设备差异。

| 数据/模型 | N | L | M | K | R流程秒 | Fast流程秒 | R/Fast | ΔBIC | ARI_R |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 合成linear | 500 | 11,752 | 1 | 2 | 119.50 | 83.93 | 1.42 | −0.000327 | 1.000 |
| 合成linear–linear | 500 | 11,766 | 2 | 2 | 1,776.02 | 81.75 | 21.72 | −0.000655 | 1.000 |
| SICdb双指标 | 50次住院 | 1,872 | 2 | 2 | 119.46 | 7.37 | 16.20 | −0.000104 | 1.000 |

表5：冻结实现的同期 R/Fast 流程计时。R 为单工作进程，Fast 为 GPU；包含各自新 K=1 拟合和持久化，排除进程启动和输入整理，每行一次计时。起点向量、优化器和实际内部迭代不同。R 原生调用合计为 118.69、1,775.03、119.34 秒，与表内含持久化的流程时间分开记录。

### 3.2 已知生成类别的模拟数据验证

九份四指标生成数据的 30 个候选均在同一完整网格验证快照下重新拟合，全部达到 `conv=1`，并通过保存状态的原始总 score 与正定观测信息审计。按预设完整网格最小 BIC 选择模型后，9/9 份选中生成 K，所选模型 ARI=1。真实标签在拟合前删除，所有候选均进入预定网格的比较；没有按真值调整起点、删除不利候选或事后改动候选范围。

![图3](../figures/validation_20261013/figure3_simulation_recovery.png)

图3：完整模拟网格的类别恢复与数值审计。a 为各候选相对于同一数据最小 BIC 的差，灰格表示预设网格外，方框标出所选 K；b 为全部 30 个候选的最大绝对总 score，虚线为 $10^{-4}$。真实 K=2、3、4 各三份，N=300，L=3,511–3,541，M=4。全部候选信息矩阵检查通过，所选模型 ARI=1；错误 K 的分类无需与生成标签完全一致。实验绑定随稿的完整网格源码快照，当前实现的附加验证见3.5节。

### 3.3 小规模真实数据上 lcmm 与 FastLCMM 的比较

50 次住院、1,872 行、双指标 K=2 的冻结同期完整流程耗时为 R 119.46 秒、FastLCMM 7.37 秒，分类一致（表5）。K=3–5 另以当前搜索机制与归档 R 终点比较，Fast 的低预算为 5 起点/外层10，常规比较预算为 20 起点/50，使用较低类别数的自身结果顺序扩展。这里评价局部解质量，不将不同分区、不同搜索流程的时间直接换算为等质量加速。

| K | R BIC | Fast低预算 BIC | 低预算 ARI_R | Fast常规 BIC | 常规 ARI_R |
| --- | --- | --- | --- | --- | --- |
| 3 | 3,295.185 | 3,117.007 | 0.506 | 3,117.007 | 0.506 |
| 4 | 2,981.344 | 2,937.274 | 0.454 | 2,933.508 | 0.338 |
| 5 | 2,847.060 | 2,787.255 | 0.386 | 2,786.803 | 0.311 |

表6：小规模小时级双指标的高 K 终点比较。N=50、L=1,872、M=2，二次时间、共同随机截距；R 为归档 5 起点/试搜10 的收敛结果，Fast 为 CPU float64、单线程、seed=20260703、启用替代局部解保留。两端均 conv=1，ARI_R 按相同住院标识对齐后计算。常规预算与 R 的工作量不同，不计算配对速度比。

Fast 的 K=4、5 终点 BIC 均低于归档 R，两端分类仍有差异；较低 BIC 说明在相同模型和输入下获得了较高似然，不证明真实分型或全局最优。低预算的三个固定 seed 均获得相同分区；提高预算后 K=4、5 的 BIC 还分别下降约 3.77 和 0.45，说明搜索质量仍受预算影响。

### 3.4 大规模真实数据的可拟合性与 lcmm 对照

全量四指标的既有同期 R 任务目标为 K=2，但在预设 1,800 秒预算内未完成 K=1 初始化。任务于 1,800.37 秒因 timeout 终止，进程树 RSS 采样峰值 0.826 GiB，未触发内存停止条件。R 没有进入 K=2 搜索，也没有返回可比 BIC。这一结果是本机、该协议下的有界时间可执行性证据，不能计算完整拟合加速倍数，不能写作内存崩溃或 R 在所有配置下都无法拟合。

同期冻结 FastLCMM 的 K=2 流程采用 20 个 R 风格起点和一类初始化预算100，在 167.99 秒完成，conv=1，BIC=2,041,744.938。当前实现则按自身 K=1→2→3→4→5 的顺序流程重新完整拟合并独立审计。两至五类各步骤耗时 178.55–670.44 秒（表7），不包含前一步已保存模型的拟合；包含一次 K=1 的整条拟合链合计 1,553.56 秒，即约 25.9 分钟，不含输入准备、进程启动及独立审计。

| K | 参数数 | 步骤秒 | BIC | 最大总score | 最小类n | RSS GiB | GPU MiB |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 2 | 18 | 178.55 | 2,041,744.938 | 2.48e-07 | 1336 | 1.765 | 103.8 |
| 3 | 22 | 252.35 | 2,008,269.536 | 8.95e-07 | 519 | 1.861 | 120.4 |
| 4 | 26 | 440.58 | 1,987,863.763 | 5.32e-06 | 262 | 1.875 | 136.9 |
| 5 | 30 | 670.44 | 1,975,708.511 | 5.21e-05 | 120 | 1.759 | 153.5 |

表7：当前实现的全量小时级四指标顺序拟合。N=6,017 次住院、L=237,249、M=4，GPU float64、CPU 单线程、seed=20260703。K=1 为一次拟合/预算80，其后每 K 为20 起点/外层50，启用替代解保留。步骤时间包含该 K 的搜索、精修和模型内检查点，不含前一步拟合和独立保存状态审计。RSS 为对应模型任务进程树采样峰值；GPU 为 PyTorch allocated 峰值，每 K 一次计时。

![图4](../figures/validation_20261013/figure4_full_hourly.png)

图4：当前全量四指标模型的步骤时间、相对 BIC 与最小硬分类规模。a 的计时范围对应表7；b 以候选 K=2–5 内最小 BIC 为零；c 为最小类别的住院次数。各模型均通过总 score 与正定观测信息审计，与前一已验证实现的 BIC 绝对差小于 $10^{-8}$、分类 ARI=1。K=5 的 BIC 最小仅是该候选网格的结果，不能证明真实类别数。

### 3.5 收敛诊断与搜索稳健性

当前源码的 18 项完整拟合覆盖两个 linear–beta 输入、一个 linear–I-spline 输入及全量四指标模型；全部保存结果通过独立复算。非线性输入分别完成 K=1、同一起点的单来源/两来源 K=2，以及两来源 K=3。三组 K=2 的两种搜索设置均得到相同 BIC 和分区；独立 beta 对照中还保留并核查了一个后验分区不同的局部解，用于下一 K 的搜索。表8 给出两来源 K=2 的代表性审计值。

| 输入 | N | L | K | BIC | 最大总score | 最小规范化信息 |
| --- | --- | --- | --- | --- | --- | --- |
| linear–beta独立对照 | 60 | 300 | 2 | 2,518.141 | 5.31e-05 | 2.05e-03 |
| linear–beta难例 | 50 | 1,177 | 2 | 4,976.290 | 7.90e-06 | 2.38e-10 |
| linear–I-spline对照 | 500 | 11,766 | 2 | 140,743.505 | 1.10e-07 | 5.08e-04 |

表8：当前实现的非线性完整拟合审计。均 M=2、CPU float64、单线程、5 起点/外层80；一类初始化为1起点/80。最后一列为原始总信息矩阵经正对角合同变换后的最小特征值，阈值由 $10^{-10}$ 与相对量级判据确定，数值不能跨不同参数化直接比较。Beta 难例略高于绝对阈值，提示弱局部识别，不能据此宣布其标准误稳定。

小规模真实数据还进行了相同 K=4 保存起点的 K=5 搜索控制。起点总数、预算、seed 和设备相同，仅改变是否分配替代局部解来源，BIC 从 2,797.495 降至 2,787.255，改善 10.240（图5）。三个 seed 的顺序流程在所测 K=3–5 上保持分区一致，但有限 seed 不能替代更广的稳健性评估。

![图5](../figures/validation_20261013/figure5_search_quality.png)

图5：高 K 搜索质量及相同初始模型的控制。a 为 Fast 两种预算相对归档 R 的 BIC 差，负值表示 Fast 较低，模型分区可能不同；b 为同一个 K=4 保存结果出发、5 起点/外层10 的 K=5 单来源与两来源搜索。b 是受控局部搜索比较，a 是不同软件流程的终点比较。所有列均为一次运行；三 seed 的分区一致性另存汇总 CSV。

总似然梯度、信息矩阵和分类结果分别验证，防止内部目标缩放、数值保护边界或日志字段不一致被误判为收敛。错误、未收敛候选及原有失败审计均保留在本地追溯记录中。任务按模型与起点增量保存，并将日志和资源采样写入独立目录。全量 R 超时调用未返回模型，保留的是调用前设置、随机状态与资源日志，不能把它描述为可从完整中间模型续跑。

### 3.6 FastLCMM 的 CPU/GPU 对照

本节两种设备均运行同一冻结 FastLCMM 实现，固定实际起点；该设备消融的源码快照与当前顺序拟合分开保存。300次住院、11,433行的三对搜索中，CPU/GPU中位时间为18.18/29.59秒；全量同五起点搜索为120.40/52.03秒，CPU/GPU=2.31。两组分类完全一致，最大BIC绝对差分别为1.75e−10和5.36e−9（表9）。小任务的设备和调用开销可抵消GPU计算收益，全量结果支持所测试负载下的设备收益，但单对全量计时不能给出稳定倍数的置信区间。

| 对照 | N | L | K/起点 | 重复 | CPU | GPU | CPU/GPU | 一致性 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 小规模搜索 | 300 | 11,433 | 2/5 | 3对 | 18.18秒 | 29.59秒 | 0.614 | ARI=1，绝对ΔBIC≤1.75e−10 |
| 全量搜索 | 6017 | 237,249 | 2/5 | 1对 | 120.40秒 | 52.03秒 | 2.314 | ARI=1，绝对ΔBIC=5.36e−9 |
| 固定参数似然及梯度 | 6017 | 237,249 | 2/不搜索 | 各20次 | 31.626毫秒 | 8.515毫秒 | 3.714 | 绝对ΔlogLik=1.16e−10，最大绝对Δgradient=2.12e−9 |

表9：同一冻结 FastLCMM 实现的设备对照。N为ICU住院次数，三项任务均为M=4，时间比为CPU时间/GPU时间。搜索使用GPU/CPU float64和相同五个保存起点，排除共用K=1与输入准备，包含搜索、精修和检查点；小规模报告三对中位数，全量为CPU后GPU的一对。固定参数行各预热三次并测20次，报告中位数；它是计算核心时间，不能替代完整搜索的加速比。CPU采用16线程。

![图6](../figures/validation_20261013/figure6_device_comparison.png)

图6：冻结 FastLCMM 实现的设备比较与固定参数计算核心。a为300次住院的三对搜索，b为全量的一对搜索，c为全量固定参数的似然及梯度评估。搜索排除共用K=1拟合与输入准备；c不包含模型搜索。计时及数值一致性见表9。起点未对齐的历史设备记录不纳入受控比较。

## 4 讨论

### 4.1 研究动机与实际意义

FastLCMM 的开发源于纵向混合模型分析中的实际计算瓶颈。类别数、链接函数、时间项或初值策略调整后，研究者需要再次拟合多个候选模型。对于大规模密集纵向数据，计算成本会累积到整个模型比较和分析迭代过程，使能够实际执行的搜索范围受到时间与硬件资源限制。

本文全量 SICdb 小时级输入包含 6,017 次住院、237,249 行记录和 4 项指标。当前 FastLCMM 在消费级笔记本 GPU 上完成 K=2–5 的顺序搜索，单步骤约 3.0–11.2 分钟，包含一次一类初始化的拟合链约 25.9 分钟；对应模型任务 RSS 峰值约 1.87 GiB，PyTorch GPU 分配峰值约 104–154 MiB。冻结版本的 500 分析单位双指标对照中，FastLCMM 与单工作进程 R 的流程分别约 82 秒和 1,776 秒，两端收敛、分类一致、绝对 BIC 差小于 0.001。这些证据支持所测机器和模型下缩短拟合等待、扩大可执行的模型搜索；其资源峰值不包含原始数据库预处理或整机 GPU 总占用。

FastLCMM 的软件贡献是把所支持 LCMM 的边际似然、精确聚合、自动微分和多初值诊断组织成可在 CPU 与 GPU 上使用的 Python 实现。研究者可保留随机效应、后验分类和 BIC 等概率模型输出，同时处理较大纵向数组。计算实现的价值由数值质量、接口可用性、性能和实际可分析规模共同评价。

R lcmm 提供更广的模型与推断功能（Proust-Lima、Philipps 和 Liquet，2017）。lme4、TMB、tramME 和 gptools 展示了模块化、自动微分或可扩展统计计算的其他实现路径（Bates 等，2015；Kristensen 等，2016；Tamási，2025；Hoffmann 和 Onnela，2025）。CPU/GPU 混合模型软件也可围绕计算实现形成可复现的软件贡献（Dinari 等，2026）。这些软件的统计目标各异，不构成相同 LCMM 的直接计时基准。

随机截距精确聚合应用 Gaussian 边际化与矩阵恒等式，在保留模型似然的同时避免逐单位构建大型稠密协方差。理论操作量描述本文指定计算路径；R 的性能仍由同输入、同模型下的实际实验评价。

### 4.2 效率证据及其解释

八项小样本和五项中规模通过场景提供限定模型的数值一致性证据。同期三组R比较在终点质量一致的前提下给出整体软件时间差；双指标收益高于单指标。全量四指标比较回答另一个问题：在预设30分钟预算下，FastLCMM完成K=2，而R未完成K=1初始化。它体现有界时间内的可拟合性，不能转换为完整拟合加速倍数。

FastLCMM内部CPU/GPU控制说明整体软件加速与设备加速应分别解释。相同五起点的全量设备搜索支持GPU收益，小规模搜索CPU更快；固定参数核心优势也小于或不同于完整流程差异。因此，“GPU始终更快”与“所有LCMM均达到同一加速倍数”均超出现有证据。决定收益的是实际观测量、模型结构、求解器开销和硬件，而不只是患者数量或记录频率的名称。

### 4.3 可靠性边界

数值收敛与搜索质量是不同问题。完整模拟网格的 30 个候选和当前 18 项端到端拟合均通过相应数值审计，但有限起点和有限预算不保证全局最优。小规模真实数据的高 K 终点与归档 R 分区不同，Fast BIC 较低可以支持局部目标质量改善，不能据此判断临床类别真值。三个固定 seed 的一致性也是有限的搜索控制证据（Hipp 和 Bauer，2006；van de Schoot 等，2017）。

多指标 beta 已完成当前完整拟合和独立审计，但难例信息矩阵较弱，且没有收敛的 R 优化终点；其推断稳定性和更广模型设置尚需相应证据。Ordinal 未纳入本文完成的数值参照，联合生存过程及部分多指标协方差功能未实现。九份明确分离的模拟评价特定网格内的类别恢复，不覆盖弱分离、极不平衡、非随机缺失、参数偏倚或区间覆盖。默认类别比例阈值用于提示，显式过滤则会改变候选资格，使用时应记录策略。

性能实验来自单台笔记本及有限重复，不能给出跨硬件普适倍数。全量 R 结果在时间上限处删失，未观察其最终终点；冻结计时与当前审计按源码和协议分别记录。真实数据绑定固定小时级输入，不评价临床分型有效性。推广到其他模型和数据规模需要相应输入、终点质量与资源证据。

### 4.4 可使用性与复现

公式接口将分析单位、时间结构、指标链接和设备选择作为显式输入，逐初值诊断使使用者能够识别局部解及未收敛候选。可公开的生成数据为安装和模型操作提供入口；数值复现绑定软件版本、依赖、种子、有效起点和计时边界。复现材料包含模型源码、公开生成数据、归档输入协议、汇总表图及统一运行入口；结果绑定相应源码快照，代码包提供默认仅核查文件的入口、明确选择后才执行的模型任务，以及逐任务验收记录；新设备完整数值复现仍需独立执行。

SICdb的访问限制与普通软件示例的可公开性不同。合成示例可以演示相同接口和计算结构，但不能复现本文SICdb表格中的原始数值。相同计算负载的复现依赖独立合法访问、固定数据版本及明确的输入生成和子集选择规则。公开合成示例和汇总结果用于演示和核对；SICdb原始结果的完整再计算由获得相应授权的使用者在本地完成。

## 5 结论

FastLCMM 为已验证连续 LCMM 提供保留边际似然目标的 Python 实现，并通过精确聚合、自动微分及可诊断搜索提高密集纵向模型的计算可用性。合格 R 参照、完整模拟网格、真实小时级任务和同一实现的设备消融分别支持数值一致性、限定设计的类别恢复、有界计算可执行性及负载相关 GPU 收益。当前端到端审计支持所验证实现的数值质量；更高类别数的局部搜索、弱信息 beta 难例和受限输入的独立重建仍按其证据范围解释。

## 计算细节、代码与数据可用性

FastLCMM 采用 Apache-2.0 许可证。完整软件源代码、公开模拟数据、复现程序及表图源文件作为随稿材料提供；论文结果通过清单绑定各批实验的源码快照、输入哈希和依赖记录。当前软件版本元数据为 1.1.1.dev0，固定发布版本及代码归档获取位置将在正式提交时落实。

复现材料按公开生成数据、数值/性能实验、受限真实输入和表图聚合组织。完整材料保留生成脚本、冻结协议、依赖版本及 R/Python 调用；新执行任务在使用者本地增量保存逐起点状态和资源日志，受限记录不随包分发。普通PC入口应以公开CPU样例演示相同模型流程；它不代替全量GPU和受限SICdb结果的精确复现。入门代码按源码接口核对；独立安装、例子输出和完整复现包的执行验收尚待完成，不预先承诺普通PC运行时间。

本研究使用SICdb 1.0.8（Rodemund、Kokoefer、Wernly 和 Cozowicz，2024a），作者已取得研究访问授权。该数据库通过PhysioNet提供，需要访问者自行完成资格认证、规定培训、研究申请和数据使用协议；作者的授权不能转授审稿人。原始数据、住院级派生输入、分类标签与包含个体记录的模型对象不随投稿包或源码仓库分发。具有相应授权的研究者应从PhysioNet独立获取该版本，并在本地使用公开处理和分析程序。公开合成例仅验证软件流程，不能替代SICdb原始结果。完整代码包包含直接读取授权 SICdb 1.0.8 原始表的独立预处理入口及输入核对协议，不依赖外部衍生数据工程。入口已通过合成表检查，真实原始表的完整重建尚未完成验收。

## 伦理、作者与基金声明

SICdb原数据库说明记录伦理批准EK Nr 1115/2021；该批准不能替代本研究机构对二次使用的审批或豁免认定。`[本研究获准使用范围、二次研究审批/豁免及编号待作者确认]`。作者姓名、单位、通讯信息、贡献、利益冲突及基金根据实际信息填写，不由软件仓库作者字段推定。

## 表图源数据

所有主文图表的数值 CSV、实验规模、预算、源码校验值及计时定义收录于完整代码包的 `paper/tables/validation_20261013` 与 `EVIDENCE_REGISTRY.json`。图表可从汇总 CSV 重建；这一操作不等于重新拟合模型。模型级复现通过独立运行入口执行并生成新的日志、保存状态及验收结果。

## 参考文献

Bates, Douglas; Mächler, Martin; Bolker, Ben; Walker, Steve (2015). Fitting Linear Mixed-Effects Models Using lme4. *Journal of Statistical Software*, 67(1), 1–48. [doi:10.18637/jss.v067.i01](https://doi.org/10.18637/jss.v067.i01).

Bauer, Daniel J.; Curran, Patrick J. (2003). Distributional Assumptions of Growth Mixture Models: Implications for Overextraction of Latent Trajectory Classes. *Psychological Methods*, 8(3), 338–363. [doi:10.1037/1082-989X.8.3.338](https://doi.org/10.1037/1082-989X.8.3.338).

Den Teuling, N. G. P.; Pauws, S. C.; van den Heuvel, E. R. (2026). Clustering of Longitudinal Data: A Tutorial on a Variety of Approaches. *Statistical Analysis and Data Mining: An ASA Data Science Journal*, 19(1), e70052. [doi:10.1002/sam.70052](https://doi.org/10.1002/sam.70052).

Den Teuling, Niek G.P.; Ungolo, Francesco; Pauws, Steffen C.; van den Heuvel, Edwin R. (2025). Latent-class trajectory modeling with a heterogeneous mean-variance relation. *Computational Statistics & Data Analysis*, 210, 108199. [doi:10.1016/j.csda.2025.108199](https://doi.org/10.1016/j.csda.2025.108199).

Den Teuling, Niek; Pauws, Steffen; van den Heuvel, Edwin (2025). latrend: A Framework for Clustering Longitudinal Data. *The R Journal*, 17(1), 108–135. [doi:10.32614/RJ-2025-006](https://doi.org/10.32614/RJ-2025-006).

Depaoli, Sarah; Heo, Ihnwhi; Jauregui, Madelin; Liu, Haiyan; Jia, Fan (2026a). A Comprehensive Evaluation of Model Selection Indices for Class Enumeration in Bayesian Latent Growth Mixture Models. *Structural Equation Modeling: A Multidisciplinary Journal*, 33(2), 157–176. [doi:10.1080/10705511.2025.2566135](https://doi.org/10.1080/10705511.2025.2566135).

Depaoli, Sarah; Qiu, Meng; Liu, Haiyan; Jauregui, Madelin (2026b). Class Selection in Growth Mixture Models: Comparing Information Criteria to Nonparametric and Parametric Bayesian Approaches. *Structural Equation Modeling: A Multidisciplinary Journal*, 33(1), 64–80. [doi:10.1080/10705511.2025.2563187](https://doi.org/10.1080/10705511.2025.2563187).

Dinari, Or; Zamir, Raz; Fisher III, John W.; Freifeld, Oren (2026). CPU- and GPU-Based Distributed Sampling in Dirichlet Process Mixtures for Large-Scale Analysis. *Journal of Statistical Software*, 116(7), 1–29. [doi:10.18637/jss.v116.i07](https://doi.org/10.18637/jss.v116.i07).

Ding, Xiao-Yan; Xu, Hai-Ping; Zhang, Jing-Ru; Chen, Han (2025). Development and validation of the Hypotensive Exposure Duration Index for mortality risk prediction in critically ill patients. *Journal of Intensive Care*, 13(1), 65. [doi:10.1186/s40560-025-00834-7](https://doi.org/10.1186/s40560-025-00834-7).

Genolini, Christophe; Falissard, Bruno (2010). KmL: k-means for longitudinal data. *Computational Statistics*, 25(2), 317–328. [doi:10.1007/s00180-009-0178-4](https://doi.org/10.1007/s00180-009-0178-4).

Hipp, J. R.; Bauer, D. J. (2006). Local solutions in the estimation of growth mixture models. *Psychological Methods*, 11(1), 36–53. [doi:10.1037/1082-989X.11.1.36](https://doi.org/10.1037/1082-989X.11.1.36).

Hoffmann, Till; Onnela, Jukka-Pekka (2025). gptools: Scalable Gaussian Process Inference with Stan. *Journal of Statistical Software*, 112(2), 1–31. [doi:10.18637/jss.v112.i02](https://doi.org/10.18637/jss.v112.i02).

Hubert, Lawrence; Arabie, Phipps (1985). Comparing partitions. *Journal of Classification*, 2(1), 193–218. [doi:10.1007/BF01908075](https://doi.org/10.1007/BF01908075).

Kock, Lucas; Klein, Nadja; Nott, David J. (2025). Deep Mixture of Linear Mixed Models for Complex Longitudinal Data. *Statistics in Medicine*, 44(23–24), e70288. [doi:10.1002/sim.70288](https://doi.org/10.1002/sim.70288).

Kristensen, K.; Nielsen, A.; Berg, C. W.; Skaug, H.; Bell, B. M. (2016). TMB: automatic differentiation and Laplace approximation. *Journal of Statistical Software*, 70(5), 1–21. [doi:10.18637/jss.v070.i05](https://doi.org/10.18637/jss.v070.i05).

Margossian, Charles C. (2019). A review of automatic differentiation and its efficient implementation. *WIREs Data Mining and Knowledge Discovery*, 9(4), e1305. [doi:10.1002/widm.1305](https://doi.org/10.1002/widm.1305).

Muthén, B.; Shedden, K. (1999). Finite mixture modeling with mixture outcomes using the EM algorithm. *Biometrics*, 55(2), 463–469. [doi:10.1111/j.0006-341X.1999.00463.x](https://doi.org/10.1111/j.0006-341X.1999.00463.x).

Nylund, Karen L.; Asparouhov, Tihomir; Muthén, Bengt O. (2007). Deciding on the Number of Classes in Latent Class Analysis and Growth Mixture Modeling: A Monte Carlo Simulation Study. *Structural Equation Modeling: A Multidisciplinary Journal*, 14(4), 535–569. [doi:10.1080/10705510701575396](https://doi.org/10.1080/10705510701575396).

Paszke, Adam; Gross, Sam; Massa, Francisco; et al. (2019). PyTorch: An Imperative Style, High-Performance Deep Learning Library. *Advances in Neural Information Processing Systems*, 32, 8024–8035.

Proust-Lima, Cécile; Philipps, Viviane; Liquet, Benoit (2017). Estimation of Extended Mixed Models Using Latent Classes and Latent Processes: The R Package lcmm. *Journal of Statistical Software*, 78(2), 1–56. [doi:10.18637/jss.v078.i02](https://doi.org/10.18637/jss.v078.i02).

Rodemund, Niklas; Kokoefer, Andreas; Wernly, Bernhard; Cozowicz, Crispiana (2024a). Salzburg Intensive Care Database (SICdb), Version 1.0.8. *PhysioNet*. [doi:10.13026/8m72-6j83](https://doi.org/10.13026/8m72-6j83).

Rodemund, Niklas; Wernly, Bernhard; Jung, Christian; Cozowicz, Crispiana; Koköfer, Andreas (2024b). Harnessing Big Data in Critical Care: Exploring a new European Dataset. *Scientific Data*, 11(1), 320. [doi:10.1038/s41597-024-03164-9](https://doi.org/10.1038/s41597-024-03164-9).

Schwarz, Gideon (1978). Estimating the Dimension of a Model. *The Annals of Statistics*, 6(2), 461–464. [doi:10.1214/aos/1176344136](https://doi.org/10.1214/aos/1176344136).

Su Q, Tang B, Li W, et al (2026). Associations Between Early Vasoactive Inotrope Score Trajectories and Clinical Outcomes in Postcardiotomy Cardiogenic Shock Patients: A Retrospective Cohort Analysis. *Journal of Cardiothoracic and Vascular Anesthesia*, 40(8), 2413–2421. [doi:10.1053/j.jvca.2026.03.049](https://doi.org/10.1053/j.jvca.2026.03.049).

Tamási, Bálint (2025). Mixed-Effects Additive Transformation Models with the R Package tramME. *Journal of Statistical Software*, 114(11), 1–40. [doi:10.18637/jss.v114.i11](https://doi.org/10.18637/jss.v114.i11).

van de Schoot, Rens; Sijbrandij, Marit; Winter, Sonja D.; Depaoli, Sarah; Vermunt, Jeroen K. (2017). The GRoLTS-Checklist: Guidelines for Reporting on Latent Trajectory Studies. *Structural Equation Modeling: A Multidisciplinary Journal*, 24(3), 451–467. [doi:10.1080/10705511.2016.1247646](https://doi.org/10.1080/10705511.2016.1247646).

van der Nest, Gavin; Lima Passos, Valéria; Candel, Math J.J.M.; van Breukelen, Gerard J.P. (2020). An overview of mixture modelling for latent evolutions in longitudinal data: Modelling approaches, fit statistics and software. *Advances in Life Course Research*, 43, 100323. [doi:10.1016/j.alcr.2019.100323](https://doi.org/10.1016/j.alcr.2019.100323).

Verbeke, Geert; Lesaffre, Emmanuel (1996). A Linear Mixed-Effects Model with Heterogeneity in the Random-Effects Population. *Journal of the American Statistical Association*, 91(433), 217–221. [doi:10.1080/01621459.1996.10476679](https://doi.org/10.1080/01621459.1996.10476679).

Xiao, Xingyao; Rabe-Hesketh, Sophia; Skrondal, Anders (2025). Bayesian Identification and Estimation of Growth Mixture Models. *Psychometrika*, 90(2), 442–475. [doi:10.1017/psy.2025.11](https://doi.org/10.1017/psy.2025.11).
