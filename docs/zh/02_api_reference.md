# 02 API 说明

当前开发快照新增 `fast_lcmm.inference_mult.infer`，用于连续多指标共同随机截距模型。它在拟合后独立计算完整协方差、SE、变换区间及警告，不重新拟合。见[接口与适用范围](09_multivariate_inference.md)。以下基线说明针对保留的拟合API。

> **1.1.1.dev1论文基准版（2026-11-23）。** 已完成的验证范围见[发布记录](../../RELEASE.md)。单指标 hlme/lcmm 支持
> `dtype="auto"`（float64）、`"float64"` 或 `"float32"`，bootstrap 保持
> 拟合精度。fixed 支持截距与一个时间
> 变量的连续原始幂，最高五次，如 `Time + I(Time^2)` 或
> `poly(Time, 2, raw=TRUE)`。`mixture=None` 使全部固定时间项具有类别特异
> 系数；部分 mixture、额外固定协变量及正交多项式会显式报错。
>
> LCMM 默认估计类别先验，固定第一类潜在截距及潜在残差尺度；不支持
> LCMM 残差相关、ordinal 随机斜率。Gaussian HLME 保留 BM/AR，公开
> loglik/AIC/BIC 为原始响应尺度。predict_y 返回原始指标尺度的固定效应
> 位置，非线性逆链接不等同于积分后的边际均值。新受试者使用拟合先验，
> 必要时须提供 classmb 协变量。多指标输出有 outcome 列，可指定
> `outcome=...`；预测区间及 ordinal 类别概率暂不支持。
>
> Hessian SE 要求完整、已收敛的单指标模型状态及有效信息矩阵，缓存完整
> 协方差用于 Wald 对比。EPOCE 只支持完整 Gaussian 状态，是边际评分。
> 缺少状态的旧产物不会被近似重建；时间样条 bootstrap/B 暂不支持。
> Bootstrap 至少需 max(10, 请求数//5) 次收敛重复。
> 详见[修复及发布记录](../../RELEASE.md)。

本文档说明当前公开 API 的用途、主要参数和适用场景。

## `hlme`

Gaussian 单指标 latent class mixed model。

```python
from fast_lcmm import hlme

fit = hlme(
    data,
    "Y ~ Time + I(Time^2)",
    subject="ID",
    ng=2,
    random="~ 1",
    mixture="~ Time + I(Time^2)",
    classmb=None,
    nwg=True,
    idiag=False,
    rep=50,
    maxiter=10,
    seed=13,
    device="cuda",
    verbose=False,
)
```

| 参数 | 含义 |
|---|---|
| `data` | pandas DataFrame，长表格式 |
| `fixed` | 固定效应公式，例如 `"Y ~ Time + I(Time^2)"` |
| `subject` | 个体 ID 列 |
| `ng` | 潜在类别数，常用 `1,2,3,4` 做比较 |
| `random` | 随机效应公式，当前支持随机截距和随机斜率 |
| `mixture` | 类别特异的时间轨迹项 |
| `classmb` | 类别成员概率协变量，例如 `"~ X1 + X2"` |
| `nwg` | 是否允许类别特异残差尺度 |
| `idiag` | 随机效应协方差是否使用对角结构 |
| `rep` | 多起点重复次数 |
| `maxiter` | 每个起点最大优化迭代数 |
| `seed` | 共享 CPU `float64` 多起点随机流的基础种子 |
| `device` | `"cuda"` 或 `"cpu"` |

## `lcmm`

单指标 latent process model，支持 outcome link。

```python
from fast_lcmm import lcmm

fit = lcmm(
    data,
    "Y ~ Time + I(Time^2)",
    subject="ID",
    ng=2,
    random="~ 1",
    mixture="~ Time + I(Time^2)",
    link="linear",
    rep=50,
    maxiter=10,
    seed=13,
    device="cuda",
    verbose=False,
)
```

| link | 说明 | R 对标 |
|---|---|---|
| `linear` | 连续指标线性 link | `link="linear"` |
| `beta` | 0-1 区间指标 | `link="beta"` |
| `splines` | 非线性连续 link | `link="5-quant-splines"` |
| `thresholds` | 有序分类指标 | `link="thresholds"` |

Python 端使用清晰的参数，不需要解析 R 风格 link 字符串；R 对标脚本负责映射参数。

## `multlcmm`

多指标 common latent process 模型，支持为每个 marker 指定不同 outcome link。

```python
from fast_lcmm import multlcmm

fit = multlcmm(
    data,
    "Y_cont1 + Y_ord ~ Time + I(Time^2)",
    subject="ID",
    ng=2,
    random="~ 1",
    link=["linear", "thresholds"],
    n_categories={"Y_ord": 4},
    rep=50,
    maxiter=10,
    gh_nodes=10,
    device="cuda",
    verbose=False,
)
```

| link | 说明 |
|---|---|
| `linear` | 连续 Gaussian marker |
| `beta` | 0-1 区间 marker |
| `splines` | 非线性连续 marker |
| `thresholds` | 有序分类 marker |

高级复现和验证控制参数：

| 参数 | 含义 |
|---|---|
| `device` | `"cuda"` 或 `"cpu"`；CUDA 是主要加速目标 |
| `dtype` | `"auto"`、`"float32"` 或 `"float64"`；需要数值可比性时应显式使用 `float64` |
| `seed` | CPU random-start stream 的基础种子 |
| `B` | 可选的一类模型或已有拟合结果，用作 minit/start model |
| `start_strategies` | 多起点方案；传入 `B` 时 `None` 使用多样化默认循环，不传 `B` 时使用带 seed 的独立随机起点 |
| `optimizer_strategy` | 优化流程，默认 `"staged"` |
| `n_finalists` | 最终精修的候选数上限，默认3；已收敛的非beta、K≤2模型只精修一个候选 |
| `search_branches` | 默认1；显式设为2时，在连续指标、共享随机截距模型中保留一个经验证的不同局部解，供后续扩类搜索使用；总优化调用仍受`rep`约束 |
| `min_class_prop` | 候选选择的平均后验类别比例下限，默认0.01；0关闭此保护，不改变严格收敛阈值 |
| `gh_nodes` | ordinal 模型的积分预算；支持的连续高斯 latent-process 路径采用解析随机效应积分 |

start strategy 约定：

- 传入 `ng=1` 的 `B` 时，默认循环为
  `trajectory_kmeans,residual_quantile,time_slope,link_mean,random_minit`；
- 不传 `B` 时：带 seed 的独立随机起点；
- `rep >= 5` 时可覆盖一轮完整默认循环；
- 一类初始化模型含beta链接时，默认改用 `marker_trajectory_kmeans,lcmm_gridsearch_like_wide,trajectory_kmeans,residual_quantile,random_minit`，同时探索指标轨迹和完整参数向量；显式指定的起点方案保持原样。
- 使用相同数据和模型结构、以已有多类拟合结果作为更高K的`B`时，新增类别先复制一个原类别并分配其先验权重；共享参数精确回读且数值保护未生效时保持原密度，后续重复起点再扰动参数。
- `lcmm_gridsearch_like` 提供R-like参数布局的起点采样；正值域的拒绝采样不保证与R提议分布或随机流相同。

当前支持：

- 多个 marker 共享一个 latent process；
- 在共同 latent-process 尺度上的 marker-specific link；
- outcome-specific residual standard deviation；
- 多指标 `linear`、`beta`、`splines`、`thresholds` link；
- nonlinear / ordinal 多指标 link 下的 random intercept。

注意：

- 显式指定依赖 minit 的 `start_strategies` 时必须传入 `B`；FastLCMM 会直接报错，不会静默忽略请求的策略。
- 模型尺度、正值/单调约束变换及 R-like 起点向量映射见[参数化与约束优化](08_parameterization.md)。
- `linear+thresholds` 计算量明显更大，验证程序中单独作为 `thresholds-special` 小样本 case，并设置 timeout。
- 多指标 nonlinear / ordinal link 当前不支持 random slope；如传入 `random="~ Time"` 会直接报错。
- float64、连续链接、随机截距模型可在末端进行有规模上限的精修（最多64个可识别自由参数）。多指标优化器内部按分析单位数缩放目标，收敛仍以总score≤`1e-4`判定。Newton步要求正定局部曲率；精修失败时不据此认定收敛。beta概率使用可微连分式和互补尾计算，避免固定积分在极端形状下失准；Jacobian直接使用解析对数密度，避免把极小密度人为截到`1e-12`。beta形状与尺度使用真实正值，数值不可表示时明确失败。数学依据见[NIST DLMF 8.17](https://dlmf.nist.gov/8.17#v)。
- 多个最终候选分别精修；结果选择、类别支持与收敛状态按下文的统一诊断规则报告。
- `multlcmm_likelihood_diagnostic()`只评估给定参数，默认使用`float64`，可显式指定`dtype`；返回值记录实际精度，避免把单精度舍入误差解释为似然不一致。
- 保留的N=50双指标 `linear+beta` R参照为conv=2，不计作收敛终点对照。当前FastLCMM非线性流程完成全部12项预设协议；新增推断还经同参数点lcmm实际似然求导核查。保存R协方差与固定点曲率比较在推断证据中分开报告。

## 结果选择与失败诊断（开发版行为变更，2026-10-08）

`hlme()`、`hlme_spline()`、`lcmm()`、`multlcmm()`共用以下可选参数：

| 参数 | 默认值 | 行为 |
|---|---|---|
| `selection_policy` | `"converged"` | 从数值有效且经过实际返回状态检查的收敛候选中选择最高似然；没有收敛候选时返回最高似然的有效备用解并警告 |
| `selection_policy="highest_loglik"` | 显式指定 | 允许返回似然更高的未收敛候选；仍保留真实`conv`和警告 |
| `class_support_policy` | `"warn"` | 小类别单独警告，默认不按类别大小改变选解 |
| `class_support_policy="filter"` | 显式指定 | 按后验平均类别比例过滤；全部不满足时返回诊断备用解，明确报告约束未满足 |
| `min_class_prop` | `0.01` | 小类别诊断或显式过滤阈值，须满足`0 <= value < 1/ng`；不是收敛阈值 |

默认选择与历史的“1%类别过滤后选择最高似然”不同。比较旧基准时必须记录策略变化；显式`selection_policy="highest_loglik", class_support_policy="filter"`可请求接近旧版的选择顺序，但实际状态检查仍会执行。历史结果和日志应保留，不可把新规则造成的状态变化写成优化器通过率提高。

结果提供`fit_status`、`numerically_converged`、`fit_warnings`、`fit_diagnostics`，并保存`rep_diagnostics`。状态区分`converged`、`converged_with_warnings`、`not_converged`和`constraint_unsatisfied`。若更高似然的未收敛候选仍在，报告`unconverged_loglik_gap`并发出警告，提示搜索尚未充分。收敛不能证明全局最优、模型可识别或类别数正确；`global_optimum_certified`始终为False。

`FitWarning`即使`verbose=False`也会通过Python标准警告机制显示，可由调用方显式捕获或设置过滤规则。全部起点数值无效时抛出`FitError`，异常的`candidate_diagnostics`保留失败原因。单指标拟合未收敛时跳过bootstrap，避免把备用解的标准误当作有效推断。`summarytable()`保留失败行；仅在收敛且显式约束满足的模型中标记最低BIC。

候选有效性要求有限似然、有限模型状态和归一化的有限后验概率。多指标总似然不再按固定绝对大小上限拒绝，避免把记录数或测量单位造成的大数值误判为失败。候选状态按收敛/类别支持两维分组保留，数量有上限；起点诊断记录不因选解而丢弃。有限精修预算见`optimization_notes`，`maxiter`不是包含所有起点和精修的总工作量。

当`multlcmm`接收满足`1 < B.ng < ng`的已拟合混合模型`B`时，复制一个类别并将该类别先验权重分配给各副本；共享参数精确回读且先验数值保护未生效时，扰动前保持原混合分布密度。既有先验下限及随机斜率协方差保护会在边界附近扰动这一等式。后续起点按先验权重降序轮换被复制的类别，而不是只复制最大类别。逐起点诊断记录实际类别、排序位置及先验下限状态。仍使用用户请求的起点数，不自动拟合更少类别的模型，也不认证全局最优。

默认连续指标的扩类初始化保留第一个未扰动起点；后续起点沿原模型后验加权的个体轨迹系数方向分开类别副本，在请求的`rep`内轮换方向与幅度。每次拟合只准备一次几何信息，仅使用观测指标与继承模型的后验概率。显式`start_strategies`保留原初始化。有限方向库用尽，或指标类型不支持、存在数值保护、资源超限时，回退到原随机扰动。`rep=1`不计算几何信息；分配前用保守代理限制额外内存256 MiB、工作量5千万，行统计按块处理。代理不能代替实测峰值内存；逐起点诊断记录实际方向、幅度、资源估计及回退原因。

复制分量的实际固定效应完全相同时，先验权重无法分别识别，不能仅凭小梯度标记为收敛。未扰动的扩类起点即使优化后出现极小数值差异，也必须在最终精修中通过正定信息矩阵检查，才能认证该候选。

可选`search_branches=2`将未扰动密度作为不优化、不认证收敛的备用状态。在有效备用局部解存在时，主分支分配`ceil(rep/2)`次优化、备用分支分配`floor(rep/2)`次优化；没有有效备用解时，保留原有分离起点并将释放的一次调用用于参数扰动。最终精修仍不超过`n_finalists`，有两个分支时为另一分支保留一个精修位置。每个结果最多保存一个通过收敛和正定信息矩阵检查、且后验概率经类别编号对齐后仍不同的备用解；概率差异阈值0.001只用于起点多样性，不改变收敛标准。后续每个K均需显式设置`search_branches=2`；从结果保存再载入也可延续备用状态。仅模型设定和有效输入（含精度）一致时复用，否则记录原因并回退。后验工作区估计超过64 MiB时不保留备用解，输入摘要按块计算。实际分支、优化调用次数、精修次数和回退原因见`optimization_notes['mode_search']`；该功能不能保证全局最优，增加的评估和状态保存开销应计入时间比较。

beta链接按对数sigmoid计算真实正形状，按指数计算真实正尺度，取消人工形状/尺度下限及上限；导入的正`beta4`也保留其真实大小。观测重标化必须严格位于(0,1)，极端坐标不可表示、连分式未收敛或概率无效时明确报告数值错误，不能靠截断宣称收敛。`epsY=0`且观测位于范围边界会失败，须显式选择合适的正`epsY`。边界极限或弱可识别性仍可能导致迭代困难；取消截断不意味着所有beta模型均存在可识别的有限极大似然解。

连续 beta 链接的 float64 随机截距精修，把训练观测中位数处的链接值作为优化位置坐标，并按局部曲率缩放步长。固定且无梯度的坐标偏移使原点精确映射到保存的原始参数，确保score与信息认证对应同一实际状态；该可逆变换不改变似然、保存参数格式或模型约束。预算为最多64个可识别自由参数、两轮各最多50次LBFGS迭代、最多12次Newton迭代，每次Newton步最多16次回溯。beta位置受浮点分辨率限制时，可尝试最多4轮原始参数score修正，每轮最多3个附属参数候选，另有最多3步联合score修正，每步最多4个回溯候选，各联合候选可使用同样有界的位置修正。接近收敛的内部参数点在下一次Newton步之前进行修正；未成功精修也可回退尝试。只有实际完整score改善且原始似然保持在舍入容差内才保留，固定及识别坐标保持不变。SVD截断仅提供搜索方向。这些是各最终候选额外的精修预算，不包含在每个起点的`maxiter`中。严格收敛仍要求原始参数下的总score≤`1e-4`、按原阈值认证的正定局部信息、预测剩余似然增益≤`tol`和无活动数值保护；score修正本身不授予认证。似然改善但不满足这些条件的结果仍报告未收敛。

`precision_objective_evaluations`按`precision_objective_evaluation_scope`计数优化坐标目标调用，不是全部模型调用次数。额外修正的尝试数、接受轮数及模型评估数由`precision_rounding_score_*`单独报告；返回迭代数包含尝试修正轮数，LBFGS迭代数及阶段数仍分别保留。位置ULP诊断保持其他参数固定；其条件分辨率估计很大，也不代表联合调整无法降低score。

`precision_joint_score_*`记录原始参数联合搜索的工作量，并分别计数目标调用、筛查及嵌套位置修正。返回迭代数包含尝试的联合步骤和所有嵌套位置修正轮数。`precision_final_information`记录提前score修正后的信息与增益复核；未发生这种复核时，认证信息保留在普通Newton轨迹中。

为限制额外曲率计算，精修与初值协方差估计采用工作量代理上限：观测标量数×自由参数数²不超过20,000,000。超限时分别记录`skipped_curvature_work_limit`或对角初值近似；这个代理不是实际耗时或内存的保证。跳过精修不会自动变更已有的收敛判定。每个最终候选保留精修或跳过诊断，即使未被选中。`fit_diagnostics["precision_certified"]`单独表示所选状态通过曲率精修认证；仅有`conv=1`不意味着通过该认证。beta诊断区分实际LBFGS迭代数、阶段数和目标评估次数。数值不可表示的初值单独记为失败，其他起点仍继续；全部失败时通过`FitError`返回诊断。

内部参数表导入工具必须显式提供`fixed_formula`。Fast参数表必须包含完整系数和附属参数，维度与指标名由公式确定；缺项、重名、非有限值和未识别项明确报错。系数名可采用实际时间变量名或旧格式的`Time`标签，但必须使用完整一致的布局。R导入器仍仅支持两类、两个指标（`linear+beta`）、二次时间模型和随机截距，不支持的布局明确报错。这些工具用于参数审计，不参与拟合结果选解。

beta链接在中心化时保留实际较小的概率尾；连分式收敛快的一侧不一定是小尾。若相反一侧的连分式收敛慢，在`a≤0.1、a/b≤1、z≤0.5、b*z≤1`的适用域内采用有预算上限的小形状对数级数：log-gamma差通过平滑的digamma差积分计算，使用16个Gauss–Legendre节点；概率通过`log1p`和`expm1`恢复，级数最多128项。几何停止包络防止整数形状下导数提前截断。依据为[DLMF 8.17.7](https://dlmf.nist.gov/8.17#ii)，计算的是同一不完全beta函数，不改变模型参数或score门槛。优化坐标在实数算术中等价，极小尺度下canonical位置参数的浮点存储仍可能限制可达到的score；不能据此自动认定收敛。

优化检查点恢复必须核对原始运行脚本摘要，以及完成事件绑定的初始、结束文件摘要。缺少历史摘要或摘要不一致时拒绝复用，旧文件保留。恢复后新生成的检查点记录自身摘要，后续恢复核验新文件，不假设两次序列化文件相同。

多指标分阶段拟合时，Adam预热保留已评估完整似然最好的状态，包括进入和结束状态；联合LBFGS不能用更差的参数覆盖较好的初始、固定链接或预热检查点。诊断记录各阶段终态与保留值，以及是否恢复参数。若退回早期阶段检查点，重新计算完整参数score，并保持未收敛，直到后续联合精修通过认证。优化迭代预算与随机流不变，参数快照和阶段边界求值会增加少量资源开销。

beta精修在缩放后信息矩阵较弱或不定时，可用阻尼Newton方向继续搜索；移位仅用于优化度量，认证仍由未移位的信息矩阵、原参数完整score和原始似然决定。预算仍为最多12次曲率迭代、每步最多16次回溯。已有似然舍入容差内的增益视为并列，按实际canonical score选择，避免算术噪声覆盖更平稳的状态。精修失败时，使用实际浮点最小间隔和单参数曲率记录位置分辨率诊断；该判断固定其他参数，不能证明不存在有限最大值，也不能证明其他参数无法调整。

同一调用内，共享标量beta形状的归一化项和小形状积分，观测计算保持向量化；不缓存跨调用的参数值或导数，独立估计且数值相同的形状参数仍保留各自的导数路径。这是同一似然计算的工作量缩减，核函数计时本身不能证明完整拟合加速。

`multlcmm(beta_start_jitter="canonical")`保留原有默认参数扰动。显式`beta_start_jitter="median"`在训练中位数链接坐标中扰动beta位置，并在形状或尺度变化后重定中心；beta多类模型必须同时提供`B`。这是实验性起点选择：同预算验证未显示稳定获益，可能只找到近乎空类的解，因此不设为默认。非beta参数的扰动尺度保持不变，实际坐标方式记录在`rep_diagnostics`中。末端的等价中位数坐标精修与这个可选起点方案是两个独立步骤。

单类初值可通过`multlcmm(..., ng=1)`取得，再显式作为多类模型的`B`；这会增加一次单类拟合的时间，必须计入完整工作流。默认不自动增加单类拟合，也不保证这一初值能改善所有模型。完整向量初值采样对正值参数采用整组拒绝采样，最多32次；耗尽时回到初值均值并记录`start_draw_fallback_to_mean`，不把beta尺度截到下限。初值协方差的有限差分对正值参数使用相对步长，失败时使用明确标记的对角近似；这是初值提议协方差，不可作为最终模型的标准误。

## Post-fit API

| 函数 | 用途 |
|---|---|
| `summarytable()` | 多个模型的摘要表 |
| `postprob()` | 后验类别概率 |
| `plot_trajectories()` | 轨迹图 |
| `plot_rep_logliks()` | 多起点 log-likelihood 图 |
| `adjusted_rand_index()` | ARI 分类一致性 |
| `hessian_se()` | Hessian 标准误 |
| `ci_beta()` | fixed effects 置信区间 |
| `wald_test()` | Wald 检验 |
| `predict_y()` | 预测轨迹 |
| `epoce()` | out-of-sample 评分 |
| `Diffepoce()` | 两个 EPOCE 结果比较 |
| `WaldMult()` | 多参数 Wald 检验入口 |
| `externVar()` | 外部变量分析入口 |
| `VarExpl()` | 解释方差入口 |

## R 封装调用方式

后续如果提供 R 包装层，建议 R 侧只负责：

1. 接收 R data.frame 和公式；
2. 转为 reticulate / Python pandas；
3. 调用 Python `fast_lcmm`；
4. 返回 R 友好的 summary、postprob 和 plots。

示意：

```r
library(reticulate)
fl <- import("fast_lcmm")

fit <- fl$hlme(
  data,
  "Y ~ Time + I(Time^2)",
  subject = "ID",
  ng = 2L,
  random = "~ 1",
  mixture = "~ Time + I(Time^2)",
  rep = 50L,
  maxiter = 10L,
  device = "cuda",
  verbose = FALSE
)
```
