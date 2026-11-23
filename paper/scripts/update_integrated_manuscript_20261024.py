"""Assemble v9 from explicit current-release and independent-device evidence."""
from pathlib import Path
import argparse,csv,hashlib,json,re,shutil

ROOT=Path(__file__).resolve().parents[2]
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--run',type=Path,required=True)
a=p.parse_args();run=a.run.resolve()
load=lambda p:json.loads(p.read_text(encoding='utf-8-sig'))
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
r=load(run/'RUN_SUMMARY.json')
assert r['state']=='completed' and r['model_source_unchanged'] and r['selected_cases']==12
release=load(ROOT/'replication/CURRENT_RELEASE_SOURCE.json')
assert r['engine_sha256']=={Path(k).name:v for k,v in release['engine_sha256'].items()}
ref=load(ROOT/'paper/replication/fastlcmm_current_20261013_233732/REPLICATION_PLAN.json')
ref={row['label']:row for row in ref['cases'] if row['mode']=='public'}
records=[]
for name,row in ref.items():
    result=load(run/name/'RESULT.json');v=load(run/name/'VERIFIED.json')
    assert result['conv']==1 and v['audit_pass']
    assert abs(result['BIC']-row['expected']['BIC'])<=.001
    records.append(dict(case=name,N=result['N'],L=result['L'],M=result['M'],K=result['K'],
        conv=result['conv'],BIC=result['BIC'],reference_BIC=row['expected']['BIC'],
        max_abs_total_score=v['max_abs_original_total_score'],
        normalized_min_information=v['min_information_eigenvalue'],information_threshold=v['information_threshold'],
        fit_sec=result['fit_elapsed_sec'],audit_pass=True,source_version=release['version'],
        input_sha256=v['input_sha256'],fitted_state_sha256=v['result_sha256']))
byname={row['case']:row for row in records}
tables=ROOT/'paper/tables/validation_20261024_integrated';tables.mkdir(exist_ok=False)
with (tables/'CURRENT_NONLINEAR_12.csv').open('w',encoding='utf-8',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
e=ROOT/'replication/evidence/current_release_20261024';e.mkdir(exist_ok=False)
for name in ('RUN_SUMMARY.json','ACCEPTANCE.json','RUN_PROTOCOL.json'):
    shutil.copy2(run/name,e/name)
for name in ('unit_regression.log','unit_regression.command.json','WHEEL_ACCEPTANCE.json','wheel_import.log'):
    shutil.copy2(run.parent/name,e/name)
for row in records:
    dest=e/row['case'];dest.mkdir()
    for name in ('RESULT.json','VERIFIED.json','CONTEXT.json','MODES_VERIFIED.json'):
        if (run/row['case']/name).exists():shutil.copy2(run/row['case']/name,dest/name)
md=ROOT/'paper/manuscript'
old=(md/'manuscript_zh_v8_independent_20261023.md').read_text(encoding='utf-8');text=old
text=text.replace('软件包名称为 `fast-lcmm`，导入名称为 `fast_lcmm`。','软件包名称为 `fast-lcmm`，导入名称为 `fast_lcmm`，本文对应版本为1.1.1.dev1。',1)
text=text.replace('软件版本元数据为1.1.1.dev0','软件版本元数据为1.1.1.dev1',1)
before='代表档一次完整运行208.24秒，不含安装；13项参照与30候选另分两组完成CPU验收，不能把分组时间视为一次整档实测。'
after='原设备代表档一次完整运行208.24秒，不含安装；另一台设备在独立CPU环境完成代表档和完整43项公开数值验收，分别用时347.88秒及2,961.32秒。数值参照沿用各实验冻结实现，当前版本的12项非线性完整验证由独立入口执行。'
assert before in text;text=text.replace(before,after,1)
sentence='并核查保留的替代局部解。'
assert text.count(sentence)==1
text=text.replace(sentence,sentence+'优化坐标用于求搜索方向；停止认证和观测信息检查在实际保存的原始识别参数中执行。精修在既定预算内调度Newton与L-BFGS步骤，完整未阻尼增益、总score和原始参数信息共同决定停止。',1)
lines=text.splitlines()
matched=[i for i,line in enumerate(lines) if line.startswith('| 非线性完整拟合 |')]
assert len(matched)==1
i=matched[0];lines[i]=lines[i].replace('10-13','10-24');text='\n'.join(lines)+'\n'
reps=[('linear–beta独立对照','beta_control_mode_K2'),('linear–beta参照输入','beta_difficult_mode_K2'),('linear–I-spline对照','spline_mode_K2')]
new_rows=['| 输入 | N | L | K | BIC | 最大总score | 最小规范化信息 |','| --- | --- | --- | --- | --- | --- | --- |']
for label,name in reps:
    row=byname[name]
    new_rows.append(f'| {label} | {row["N"]} | {row["L"]:,} | {row["K"]} | {row["BIC"]:,.3f} | {row["max_abs_total_score"]:.2e} | {row["normalized_min_information"]:.2e} |')
all_tables=re.findall(r'^\|.*(?:\n\|.*)*',text,re.M)
assert len(all_tables)==13
text=text.replace(all_tables[4],'\n'.join(new_rows),1)
old_caption=next(line for line in text.splitlines() if line.startswith('表5：'))
value=byname['beta_difficult_mode_K2']['normalized_min_information']
caption=('表5：当前版本非线性模型完整拟合及保存状态复算。均M=2、CPU float64、单线程、5起点/外层80；一类初始化为1起点/80。最小规范化信息为原始识别参数的总信息矩阵经正对角合同变换后的最小特征值，判据结合 $10^{-10}$ 绝对阈值与相对量级。N=50的linear–beta输入最小值为 $'+f'{value/1e-10:.2f}'+r'\times10^{-10}$，在此参数化下局部曲率较平。')
text=text.replace(old_caption,caption,1)
text=text.replace('共12项非线性完整拟合，保存结果均通过复算。','共12项非线性完整拟合，在当前1.1.1.dev1版本中全部收敛并通过保存状态独立复算。',1)
text=text.replace('R并行流程含初始化、集群启动、逐调用保存及末端对象/后验导出，排除包加载和集群关闭；Fast使用原驱动的模型流程计时，SICdb小样本行止于模型返回、排除末端汇总和后验导出。平均试搜时间取实际试搜调用耗时的算术均值。不同配置的墙钟时间另留存。','完整流程包括初始化、试搜与末端优化，R并行另计集群启动；逐项计时边界、导出及检查点的计入范围与平均试搜定义见补充材料S4。',1)
needle='输入哈希、种子、实际起点与源码清单将结果连接到相应实验，逐任务日志和保存状态支持运行核查。'
text=text.replace(needle,needle+'独立i7-7700与RTX3060设备完成纯CPU公开数值验证及GPU规模实验，全部43项公开数值验收和K=1–5规模候选通过；设备对照分类一致，详见补充表S4。',1)
needle='表图重建入口按正文顺序从汇总CSV生成图1–7；'
text=text.replace(needle,'当前非线性表5由 `run_full.py --scope nonlinear` 使用本版本源码生成，12项完整记录见 `paper/tables/validation_20261024_integrated/CURRENT_NONLINEAR_12.csv`。'+needle,1)
before_tables=re.findall(r'^\|.*(?:\n\|.*)*',old,re.M);after_tables=re.findall(r'^\|.*(?:\n\|.*)*',text,re.M)
for i in range(13):
    if i not in (1,4):assert before_tables[i]==after_tables[i],i+1
source=md/'manuscript_zh_v9_integrated_20261024.md';assert not source.exists();source.write_text(text,encoding='utf-8')
supp=(md/'manuscript_supplement_zh_v8_independent_20261023.md').read_text(encoding='utf-8')
supp=supp.replace('新设备纯CPU轮子的全新安装和运行仍待独立验收；作者本机隐藏GPU的测试不替代新设备验收。','独立设备已在纯CPU PyTorch环境完成默认档和完整43项公开数值验收，见补充表S4；与作者本机隐藏GPU的测试分开记录。',1)
supp+='''

## S5 独立设备复现

第二台设备为Windows10、i7-7700（4核/8线程）、约31.94 GiB内存及RTX3060 12 GiB。分别建立Python3.11.14、PyTorch2.11.0+cpu与2.11.0+cu130环境，其余锁定数值依赖与原设备一致。完整公开数值档使用各任务冻结源码，未重新运行R。全部43项通过，9/9模拟选择生成K且所选ARI=1；BIC最大绝对差约2.1e-9。公开输入的SHA256与原设备一致。

| 实验 | 输入/范围 | 原设备秒 | 独立设备秒 | 数值核对 |
| --- | --- | --- | --- | --- |
| CPU代表档 | 入门例及12个验收终点 | 208.24 | 347.88 | 整档通过；CUDA隐藏 |
| CPU完整公开档 | 13项参照＋30候选 | 原设备分组验收 | 2961.32 | 43/43通过，9/9恢复生成K |
| GPU规模拟合链 | N=6000、L=240000、M=4，K1–5 | 1708.23 | 2365.26 | 五个K复算通过，BIC最大差3.26e-9 |
| 同五起点CPU | 同一公开输入，K2 | 125.75 | 279.32 | CPU/GPU分类一致，ARI=1 |
| 同五起点GPU | 同一公开输入，K2 | 68.49 | 93.03 | 两端BIC绝对差1.51e-9 |

补充表S4：独立设备公开数值与计算流程复现。CPU代表档和完整档为各自入口墙钟，规模链和设备对照为协议内拟合时间，均不含安装。原设备完整公开数值档分组验收，不填入拼接的整档时间。设备CPU/GPU时间比分别为1.84与3.00；两设备均为一对CPU后GPU，宿主CPU线程数16、共享K1、逐元素重放相同五个优化前初始向量。GPU规模BIC均选择K4，K5最小硬分类17。性能记录沿用各自冻结源码，不作为新修复版本的性能重测。

## S6 当前版本非线性认证

1.1.1.dev1在实际返回的原始识别参数上重算信息证书，优化坐标的Hessian只用于搜索方向及完整未阻尼增益评估。保留原score、信息阈值、似然容差、起点数及精修预算，不以阻尼后的增益代替停止标准。候选选择使用当前状态认证，先前搜索错误另保留为诊断。

原beta难例K1及其三项依赖在独立设备修复验证中全部通过，四项beta对照也通过。当前整合入口另在原设备完成三组公开非线性输入的12项完整验证，全部conv=1并通过未修改的独立原始行似然、score、信息及后验检查；须保留模式的项也通过相应核查。表5使用这一轮当前源码结果，未混用先前的诊断值或时间。逐项CSV、输入校验值、参考行、源码哈希及执行记录随包提供。
'''
(md/'manuscript_supplement_zh_v9_integrated_20261024.md').write_text(supp,encoding='utf-8')
provenance=dict(version=release['version'],current_run=str(run),current_engine_sha256=r['engine_sha256'],
    nonlinear_cases=12,all_pass=True,table5_source='CURRENT_NONLINEAR_12.csv',
    source_sha256=sha(source),unchanged_v8_tables=[i for i in range(1,14) if i not in (2,5)],
    table2_changed_only_nonlinear_source_date=True,figures_unchanged=7,
    original_13_CSV_unchanged=True,R_jobs=0,SICdb_jobs=0,
    independent_device_evidence='replication/evidence/independent_device_20261024/REPLICATION_SUMMARY.json')
(tables/'INTEGRATION_PROVENANCE.json').write_text(json.dumps(provenance,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
reply=(ROOT/'paper/revisions/FastLCMM_五项外审意见_逐条回复_独立合成修订_20261023.md').read_text(encoding='utf-8')
reply=reply.replace('（独立合成基准修订版）','（收敛修复整合版）',1)
intro=reply.split('\n\n')[1]
reply=reply.replace(intro,'对应正式中文稿v9“收敛修复整合”，软件1.1.1.dev1。保留合成正确性、合成性能、SICdb真实应用的章节顺序；本轮合入经独立设备核查的beta认证及候选选择修复，并通过当前入口重新完成12项公开非线性验证。原数值参照、R/SICdb和性能实验按各自冻结来源保留，旧稿及旧包不覆盖。',1)
needle='CPU验收汇总为新版补充表S1。'
reply=reply.replace(needle,needle+'独立i7-7700设备在纯CPU PyTorch环境另一次完成43项完整公开验收，用时2961.32秒，9/9类别恢复；独立RTX3060完成公开GPU K1–5，BIC最大差约3.26e-9，同起点CPU/GPU比3.00。新增复现证据集中在补充表S4。',1)
reply=reply.replace('后者仍待独立完成','该CPU安装与完整入口已在独立设备完成，结果单列',1)
b=reply.index('原10张正文表的数据行全部保留')
end=reply.index('\n\n以下事实继续明确报告',b)
replacement='''表5更新为当前1.1.1.dev1源码的非线性代表终点，表2同步非线性源码日期为10月24日；其余11张正文表的数值行保留，原13份CSV不覆盖。七图未改动，29条文献保留。

两个生产文件和两个新增测试合入当前源码，版本元数据同步至1.1.1.dev1。当前入口`run_full.py --scope nonlinear`使用修复后的20个模块；旧入口由`--scope nonlinear-archived`显式选择。重建wheel与源码逐文件一致，并完成隔离安装和导入核对。当前20个模块、历史20个模块和原13份CSV按各自清单校验，不再误用旧源码哈希否决合法修复。

独立设备原beta难例K1失败的原因是内部优化坐标证书与原始参数独立证书的定量阈值不一致。修复在实际返回的原始参数上认证，保持原模型、似然、数据、seed、起点数、预算及阈值，并重排既定精度步骤。当前状态认证可恢复早期搜索试探错误，历史错误保留。独立设备难例4项及对照4项均通过；本机合入后重新执行239项相关测试及三组12项当前非线性完整拟合，全部通过。没有用放宽曲率阈值或案例特判代替修复。

难例仍为弱曲率模型，认证通过不扩大其统计推断结论。代码和新结果来源由`CURRENT_RELEASE_SOURCE.json`与`validation_20261024_integrated/`关联；修复前失败、修复过程和历史结果保留为审计证据。本轮无R、SICdb或大规模性能重跑。
'''
reply=reply[:b]+replacement+reply[end:]
reply=reply.replace('独立新设备完整验收、作者声明、正式发布信息和英文JSS稿仍按原计划处理。','独立设备公开CPU及GPU复现、beta定向修复验收均已有证据；R与SICdb仍按实际范围报告。作者声明、正式发布信息和英文JSS稿仍按原计划处理。',1)
reply=reply.replace('文件名含“独立合成修订”；本轮完整验收为 `FastLCMM_独立合成基准修订与验收_20261023.md`','文件名含“修复整合”；本轮完整验收为 `FastLCMM_收敛修复整合与发布验收_20261024.md`',1)
(ROOT/'paper/revisions/FastLCMM_五项外审意见_逐条回复_整合版_20261024.md').write_text(reply,encoding='utf-8')
unit=(run.parent/'unit_regression.log').read_text(encoding='utf-8')
assert '239 passed' in unit
wheel=load(run.parent/'WHEEL_ACCEPTANCE.json')
report=f'''# FastLCMM 收敛修复整合与发布验收

日期：2026-10-24。软件版本1.1.1.dev1；中文稿v9“收敛修复整合”。

## 完成内容

经核查后合入交付包第六版的`_beta_optimizer.py`、`_multlcmm.py`及两个新增测试；生产补丁字节保持交付包最终版，`__init__.py`和项目元数据另作版本升级。原文件逐项备份，历史源码、结果、CSV及旧ZIP保留，未执行Git提交或推送。

当前`--scope nonlinear`明确指向当前源码；`--scope nonlinear-archived`保留旧版。表3/4及图3的历史数值复现仍按原计划导入冻结实现，不冒充当前源码新拟合。原始数据、参考BIC、起点数、seed、外层/精修预算及未修改的独立验证器继续使用。

## 当前入口实际验收

本机合入后239项相关测试通过（含14个新增测试，不另相加）。当前非线性入口共12项全部conv=1、固定参考容差和独立原始行核查通过，控制器墙钟{r['actual_elapsed_sec']:.2f}秒。每个CONTEXT的20个模块哈希与当前发布清单一致；输入及执行参数保存在RUN_PROTOCOL，完整日志和优化检查点保存在`replication_results/release_integration_20261024/`。

| 案例 | BIC | 原始score | 最小规范化信息 | 拟合秒 | 结果 |
|---|---:|---:|---:|---:|---|
'''
for row in records:
    report+=f'| {row["case"]} | {row["BIC"]:.9f} | {row["max_abs_total_score"]:.5e} | {row["normalized_min_information"]:.5e} | {row["fit_sec"]:.2f} | 通过 |\n'
report+=f'''
新版wheel为`fast_lcmm-1.1.1.dev1-py3-none-any.whl`，SHA256 `{wheel['wheel_sha256']}`。20个模型文件与当前源码逐字节一致，已安装到隔离target目录并导入验证版本和路径；不将这一target安装冒称第三台新设备的全新环境验收。历史dev0 wheel留在旧包，本轮新包只提供当前wheel。

完整性验收分别检查当前20个模块、原归档20个模块及原13份CSV。新的CURRENT_RELEASE_SOURCE记录合法版本差异，旧归档清单不变。

## 稿件和表图

表5三行代表终点及其score/信息更新为本轮当前源码结果，表2仅修改非线性源码日期。其余11张正文表的数值行、七图、原性能时间、R结果及SICdb结果保留；没有把新beta结果和旧运行时间/旧源码哈希混为一轮。正文增加原始参数认证说明和独立设备复现证据；补充表S4列独立设备数值和性能，明确其冻结源码来源。

独立i7-7700设备完整CPU档43项通过、约49.36分钟；RTX3060规模链净拟合约39.42分钟，K1–5全通过，同起点CPU/GPU比3.00。它们是已经实际完成的独立证据，与原设备隐藏CUDA测试分开记录。当前beta修复在原设备的12项验证及独立设备的8项定向结果各自保存来源。

## 交付与未执行范围

正式稿、补充材料、五项审核回复和新的整合复现包单独命名；旧版本不覆盖。最终文档排版检查、成包逐文件哈希及解压验证将分别记录在QA和ZIP同名acceptance旁文件。

本轮未启动R、SICdb或公开规模链重测；不声称所有历史实验都用新源码重跑。作者信息和声明仍需按真实情况补齐，英文JSS稿尚未生成。beta弱曲率难例的原阈值保持不变，通过数值认证不等于充分统计识别或全局最优证明。
'''
(ROOT/'paper/revisions/FastLCMM_收敛修复整合与发布验收_20261024.md').write_text(report,encoding='utf-8')
print(json.dumps(provenance,ensure_ascii=False))
