"""Reorder existing evidence by data type. No model calls or numeric source edits."""
from pathlib import Path
import csv,hashlib,json,re,time
from collections import Counter

ROOT=Path(__file__).resolve().parents[2]
BASE=ROOT/'paper/manuscript'
SOURCE=BASE/'manuscript_zh_v6_reproducibility_20261023.md'
OUTPUT=BASE/'manuscript_zh_v7_structured_20261023.md'
T=ROOT/'paper/tables/validation_20261023_structured'
E=ROOT/'replication/evidence'
started=time.perf_counter()
old=SOURCE.read_text(encoding='utf-8')
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()

def section(prefix):
    start=re.search(r'^'+re.escape(prefix)+r'.*$',old,re.M).end()
    end=re.search(r'^#{1,3} ',old[start:],re.M)
    return old[start:start+end.start()].strip() if end else old[start:].strip()

tables=re.findall(r'^\|.*(?:\n\|.*)*',old,re.M)
assert len(tables)==10

def remap(text):
    mapping={1:1,2:2,3:3,4:4,6:10,7:11,8:5,9:12,10:13}
    text=re.sub(r'表(\d+)',lambda m:'表'+str(mapping.get(int(m[1]),int(m[1]))),text)
    text=re.sub(r'图(\d+)',lambda m:'图'+str({1:1,2:2,3:3,4:6,5:5,6:7}[int(m[1])]),text)
    return text

def image(number,name):
    return f'![图{number}](../figures/validation_20261023_structured/{name}.png)'

def table(rows):
    return '\n'.join('| '+' | '.join(map(str,row))+' |' for row in rows)

def readcsv(path):
    with Path(path).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))

scale=readcsv(E/'SUPPLEMENT_S1_PUBLIC_SCALE.csv')
device=readcsv(E/'SUPPLEMENT_S2_PUBLIC_DEVICE.csv')[0]
parallel=readcsv(E/'SUPPLEMENT_S3_R_PARALLEL.csv')
assert len(scale)==5 and sum(r['state']=='completed' for r in parallel)==7

serial_lines=tables[4].splitlines()
public_serial='\n'.join(serial_lines[:2]+serial_lines[2:4])
sicdb_serial='\n'.join(serial_lines[:2]+serial_lines[4:5])
assert len(serial_lines)==5

protocol=tables[1].splitlines()
# Preserve every original row and its values, then group public rows first.
protocol='\n'.join(protocol[:2]+[protocol[i] for i in [2,3,5,9,4]]+[
 '| 公开规模顺序拟合 | 6,017 | 237,249 | 4 | 1→2→3→4→5 | K1为1起点/80；其后20起点/50 | 10-13 |',
 '| 公开规模CPU/GPU搜索 | 6,017 | 237,249 | 4 | 2 | 相同五起点/外层50；共享K1 | 10-13 |',
]+[protocol[i] for i in [6,7,8,10]])

head=old[:old.index('### 2.4')]
abstract=('潜在类别混合模型可联合描述群体间轨迹异质性与个体内重复测量相关性，但密集、多指标纵向数据的似然计算和多初值搜索增加了反复拟合的成本。本文介绍FastLCMM，一款基于Python和PyTorch、支持CPU与GPU的统计软件，将连续随机效应解析边际化、共同随机截距精确聚合与自动微分结合，提供多初值搜索、末端精修、后验分类及收敛诊断。八项小样本和五项500单位模型与收敛的R lcmm参照分类完全一致，绝对BIC差均小于0.001；九份四指标模拟的30个候选均通过保存状态复算，9/9恢复生成类别数，所选调整兰德指数为1。公开生成的6,017单位、237,249行四指标数据完成一至五类别拟合链，用时31.50分钟；同五起点CPU/GPU时间比为2.04。500单位双指标任务在R起点8进程配置下的R/FastLCMM时间比为5.37，单指标任务则由R更快完成。在包含6,017次ICU住院、237,249行小时级记录的SICdb四指标输入上，FastLCMM完成两至五类别顺序拟合，单步耗时179–670秒，含一类初始化的拟合链约25.9分钟。FastLCMM为连续LCMM提供可诊断的Python分析流程，支持密集纵向数据的模型拟合与比较。')
head=re.sub(r'(?<=## 摘要\n\n).*?(?=\n\n关键词)',lambda _:abstract,head,flags=re.S)
head=head.rstrip()+'''

#### 2.3.4 公开复现入口

复现入口按计算目的分档：`run_default.py`在CPU执行入门例与代表性数值验证，显式隐藏CUDA且不启动R；`run_full.py --device cpu`覆盖公开合成参照与全部模拟候选。默认档使用注明来源的既有R数值参照，重新拟合R须另行启用。代表档一次完整运行208.24秒，不含安装；13项参照与30候选另分两组完成CPU验收，不能把分组时间视为一次整档实测。输入生成、版本、种子、耗时和表图覆盖随运行记录保存，验收汇总见补充表S1。公开规模实验及需授权的SICdb任务使用独立入口。

### 2.4 合成数据的数值与类别恢复设计

#### 2.4.1 跨软件数值参照

'''+section('### 2.4').split('\n\n')[0]+'''

小样本合成参照包含N=50、L=1,177、K=2的九项连续模型，包括三项HLME、三项单指标链接模型及三项双指标模型。中规模参照包含N=500、K=2的五项链接组合。两端在相同输入和模型规格下分别使用各自的初值生成与优化流程，评价收敛、边际似然及分类结果。

#### 2.4.2 已知类别的模拟

'''+section('### 2.5')+'''

#### 2.4.3 非线性链接与局部解诊断

三组合成输入用于评价非线性链接与保存状态：linear–beta独立对照N=60、L=300，linear–beta参照输入N=50、L=1,177，linear–I-spline对照N=500、L=11,766，均为双指标。各输入完成K=1、共享同一起点的单来源/两来源K=2及两来源K=3。采用CPU float64、单线程，K=1为1起点/预算80，其后为5起点/外层80；以原始行似然、总score、观测信息及后验结果独立复算保存状态，并核查保留的替代局部解。

### 2.5 合成数据的性能与规模设计

#### 2.5.1 中规模流程计时与R并行

公开跨软件计时采用N=500的单指标linear及双指标linear–linear输入，均K=2、二次时间与共同随机截距。原串行协议的R一类初始化/候选试搜/最终优化预算为100/10/100，候选数50，convB、convL、convG均为$10^{-4}$；FastLCMM采用对应完整API流程。补充并行实验分别改变模型内nproc和gridsearch的cl，不嵌套并行，保留输入、模型、起点数和阶段预算。cl使用原生集群随机数流，控制起点数和预算，不要求与串行逐位相同。各配置增量保存初始状态、原生结果和实际调用时间。

#### 2.5.2 公开规模基准及设备比较

为使公开性能基准与第2.6节SICdb任务的输入规模可比，预先匹配分析单位数、总行数、指标数及每单位中位行数，独立生成N=6,017、L=237,249、M=4、每单位中位30行的合成输入，小时值为0–72。生成机制设四类二次轨迹、共同Gaussian随机截距及指标特异误差，seed=20261023，不读取SICdb记录。这里匹配的是输入规模，轨迹、噪声和类别结构由生成机制决定。输入均值/标准差及时间缩放由清单固定。先拟合K=1（1起点/预算80），再顺序拟合K=2–5（每K为20起点/外层50），显式使用前一步保存模型并保留替代局部解。

同实现设备比较共享保存的K=1结果，使用K=2、五起点、外层预算50、float64，两端宿主CPU均16线程。GPU逐元素重放CPU优化前保存的五个实际初始向量，进行一对CPU后GPU计时；不向GPU传入CPU优化后的终点。输入准备及K=1排除在搜索计时外，保存和重放I/O计入；两端结果另行独立复算。

### 2.6 SICdb真实数据与实验设计

'''+section('### 2.6')+'''

小规模K=2流程的R使用5起点、初始化100/试搜10/最终100；并行扩展分别采用模型内8进程和起点8进程，Fast沿用相应API预算。K=3–5比较R终点与Fast两种搜索预算：5起点/外层10、20起点/外层50。相同K=4保存起点的K=5控制实验保持总起点数、预算、seed和设备不变，仅改变是否分配替代局部解来源；另以三个固定seed比较顺序搜索分区。

真实数据设备实验使用300次住院（11,433行）和全量四指标输入。CPU与GPU均运行FastLCMM，控制float64、共享K=1及五个实际起点，K=2、外层预算50；300次住院执行三对交替顺序计时，全量执行一对CPU后GPU计时。固定参数实验测量同一参数下的似然及梯度，各预热三次、测20次。

### 2.7 统计指标、计时与运行环境

'''
m27=section('### 2.7').split('\n\n')
head+='\n\n'.join(m27[1:3])+'\n\n'
head+='运行机器采用Intel Core i7-14650HX、NVIDIA GeForce RTX 5060 Laptop GPU、约15.6 GiB可见RAM；Python 3.11.14、PyTorch 2.11.0+cu130、CUDA 13.0。参照为R 4.5.1与lcmm 2.2.2。表6和表9的原计时使用单工作进程R及GPU FastLCMM；新增并行配置列于补充表S2、S3。内部CPU/GPU比较的CPU使用16线程。R并行流程含初始化、集群启动、逐调用保存及末端对象/后验导出，排除包加载和集群关闭；Fast使用原驱动的模型流程计时，SICdb小样本行止于模型返回、排除末端汇总和后验导出。平均试搜时间取实际试搜调用耗时的算术均值。不同配置的墙钟时间另留存。\n\n'
head+=protocol+'\n\n表2：实验规模、模型预算与源码对应关系。按合成数据与SICdb任务分组，日期均为2026年并表示模型源码归档；同一源码可在后续日期按记录协议重新运行。小规模高K的具体源码及最终K=5重放对应关系见复现清单。N为分析单位数，L为纵向行数，M为指标数，K为类别数。\n\n'

results='''## 3 验证与计算性能

结果先报告合成数据的数值正确性与类别恢复，再评价公开输入的计算性能和规模扩展，最后在SICdb小时级真实输入上验证软件流程与资源需求。

### 3.1 合成数据：模型正确性与搜索质量

#### 3.1.1 跨软件数值一致性

八项小样本连续模型同时达到两端收敛、ARI=1及对齐分类完全一致，绝对BIC差均小于0.001（表3）。其中包括三项Gaussian单指标模型、三项单指标链接模型和两项双指标组合。

'''+tables[2]+'\n\n'+remap('表3：小样本连续模型数值比较。N=50、L=1,177、K=2，Fast使用GPU、5起点/外层50，ΔBIC=Fast−R。第九项双指标linear–beta的R参照未收敛（conv=2），其R BIC为4,977.098；FastLCMM的拟合与曲率结果见表8。')+'\n\n'+image(2,'figure2_continuous_reference')+'''

图2：八项小样本连续模型的BIC差。ΔBIC=FastLCMM−R，模型设置见表3。

五项N=500、K=2完整API搜索均达到conv=1，与R参照分类完全一致，绝对BIC差为0.000327–0.000706（表4）。这些实验使用公共拟合流程，依次执行初始化、候选搜索和自动精修。

'''+tables[3]+'''

表4：N=500完整API验证。全部K=2、50起点/外层10、GPU float64、seed=13。列示该组原协议的完整流程时间；跨软件性能比较见第3.2.1节。

八项小样本与五项中规模公开输入另在CPU重新拟合，13项数值验收全部通过；R采用明确标记的既有数值参照。CPU重跑记录和执行范围见补充表S1。

#### 3.1.2 已知类别的模拟恢复

九份四指标生成数据的30个候选全部达到conv=1，并通过保存状态的总score与正定观测信息检查。按预设网格最小BIC选择模型后，9/9份选中生成K，所选模型ARI=1。拟合仅使用观测数据，生成标签在选模后用于评估；全部候选及诊断随复现材料提供。

'''+image(3,'figure3_simulation_recovery')+'''

图3：预设模拟网格的类别恢复与数值诊断。a为各候选相对于同一数据最小BIC的差，灰格表示预设网格外，方框标出所选K；b为全部30个候选的最大绝对总score，虚线为$10^{-4}$。真实K=2、3、4各三份，N=300，L=3,511–3,541，M=4。全部候选通过信息矩阵检查，所选模型ARI=1。

这30个候选另在CPU重跑并通过原始行似然、score、信息矩阵及后验结果独立复算，9/9仍按BIC恢复生成类别数，所选ARI均为1；候选BIC与原记录最大绝对差2.06e−9。

#### 3.1.3 非线性链接与局部解诊断

两个linear–beta输入和一个linear–I-spline输入各完成K=1、同一起点的单来源/两来源K=2及两来源K=3，共12项非线性完整拟合，保存结果均通过复算。三组K=2的两种搜索设置得到相同BIC与分区；独立linear–beta对照另保留并核查了后验分区不同的局部解，用于下一K的搜索。表5列出两来源K=2的代表性结果。

'''+tables[7]+'\n\n'+remap(section('### 3.5').split('\n\n')[2])+'''

### 3.2 合成数据：计算性能与规模扩展

#### 3.2.1 中规模跨软件计时与R并行对照

原单工作进程协议的500单位单指标与双指标完整流程时间比分别为1.42和21.72，两组均收敛、ARI=1且绝对BIC差小于0.001（表6）。

'''+public_serial+'''

表6：公开合成输入的原单工作进程R与GPU FastLCMM计时。N=500、K=2，单/双指标分别50起点。ΔBIC=Fast−R；计时定义见第2.7节。本表保持原配对结果，新增并行运行另列补充表S2。

新计时中，单指标R串行、模型内8进程、起点8进程分别为125.45、410.22、24.36秒，对应FastLCMM GPU流程69.37秒；双指标R模型内8进程和起点8进程分别为772.20、443.58秒，对应FastLCMM为82.56秒。所有完成终点两端conv=1、ARI=1、绝对BIC差小于0.001。起点8进程的R/Fast比为0.35和5.37：单指标由R更快完成，双指标由Fast更快完成。两组并行方式独立报告，平均试搜时间及详细协议见补充表S2。

#### 3.2.2 与实战同规模的公开合成基准

该公开合成输入有意与SICdb实战匹配N=6,017、L=237,249、M=4及每单位中位30行，使相同输入规模的性能试验可由公开程序独立运行；观测值来自第2.5.2节的四类生成机制。K=1–5均收敛并通过原始行独立复算，K=2–5步骤时间为151.36、249.28、437.76和1,040.78秒；含一次K=1初始化的累计拟合时间为1,889.88秒，即31.50分钟。BIC最低为生成的K=4（表7）。

'''+table([['K','步骤秒','BIC','最大绝对总score','最小类n','RSS GiB','GPU MiB'],['---']*7]+[
 [r['K'],f"{float(r['fit_sec']):.2f}",f"{float(r['BIC']):.3f}",f"{float(r['max_abs_total_score']):.2e}",r['min_class_n'],f"{float(r['RSS_GiB']):.3f}",f"{float(r['GPU_MiB']):.1f}"] for r in scale])+'''

表7：与SICdb实战同规模的公开合成输入四指标顺序拟合。N=6,017、L=237,249，GPU float64、CPU单线程，seed=20261023。K=1为一次初始化；K=2–5各20起点/外层50，顺序使用较低K结果并保留替代解。步骤时间不含数据生成及独立状态复算。

进程树RSS峰值约1.75–1.84 GiB，GPU分配峰值约87–154 MiB（含K=1）。K=5最小硬分类为7个单位，其BIC高于K=4；该候选完整保留。图4概括步骤时间、相对BIC及最小类别规模。

'''+image(4,'figure4_public_scale')+'''

图4：公开合成规模基准。a为各K步骤拟合时间，b为相对于网格最小值的BIC差，c为最小硬分类规模。生成类别数为4，预设候选全部保留。

#### 3.2.3 同起点CPU/GPU比较

相同公开输入上的五起点搜索，CPU为143.90秒、GPU为70.53秒，CPU/GPU=2.04。两端ARI=1、绝对BIC差5.82e−10，并分别通过保存状态独立复算（表8）。

'''+table([['N','L','M','K/起点','CPU秒','GPU秒','CPU/GPU','绝对ΔBIC','ARI'],['---']*9,
 ['6,017','237,249','4','2/5',f"{float(device['cpu_sec']):.2f}",f"{float(device['gpu_sec']):.2f}",f"{float(device['cpu_over_gpu']):.2f}",f"{float(device['absolute_BIC_difference']):.2e}",f"{float(device['ARI']):.3f}"]])+'''

表8：公开合成输入的同实现设备对照。float64、宿主CPU16线程，共享K=1模型，外层预算50，逐元素重放相同五个实际初始向量。单对CPU后GPU计时，输入准备及K=1排除在搜索时间之外，保存/重放I/O计入。

### 3.3 真实数据：SICdb小时级应用

#### 3.3.1 小规模数值与性能对照

50次住院、1,872行、双指标K=2的原单工作进程R/Fast完整流程时间比为16.20；两端收敛、分类一致，绝对BIC差小于0.001（表9）。

'''+sicdb_serial+'''

表9：SICdb小规模双指标原计时。二次时间、共同随机截距，K=2，5起点。R为单工作进程，Fast使用GPU，ΔBIC=Fast−R。与表6保持同一组原串行比较协议，新增R并行结果另列补充表S3。

新配对运行中，R模型内8进程为82.17秒，起点8进程为53.49秒，FastLCMM GPU为7.15秒；起点并行R/Fast=7.48。两端均conv=1、ARI=1、绝对BIC差小于0.001。平均试搜时间、软件版本及计时范围见补充表S3。

#### 3.3.2 高K搜索与预算敏感性

同一50次住院双指标输入以K=3–5比较FastLCMM两种搜索预算与R终点：低预算为5起点/外层10，常规预算为20起点/50，均使用较低类别数的自身结果顺序扩展。

'''+tables[5]+'\n\n'+remap(section('### 3.3').split('\n\n')[2])+'\n\n'+section('### 3.3').split('\n\n')[3].replace('表6','表10')+'''

从相同K=4保存起点进行K=5搜索控制，保持起点总数、预算、seed和设备相同，仅改变是否分配替代局部解来源，BIC从2,797.495降至2,787.255，改善10.240。三个seed的低预算顺序流程在所测K=3–5上保持分区一致（图5）。

'''+image(5,'figure5_search_quality')+'''

图5：SICdb小规模输入的搜索预算与替代局部解。a为两种FastLCMM预算相对R终点的BIC差；b从同一个K=4保存结果出发，以5起点/外层10比较K=5的单来源与两来源搜索。三seed的分区比较另见汇总结果。

#### 3.3.3 全量SICdb四指标顺序拟合与R预算对照

'''+remap(section('### 3.4').split('\n\n')[0])+'''

FastLCMM按K=1→2→3→4→5顺序完成拟合及保存状态复算。K=2–5各步骤耗时178.55–670.44秒（表11）；含一次K=1初始化的拟合链累计1,553.56秒，约25.9分钟。模型任务RSS峰值约1.87 GiB，PyTorch GPU分配峰值约104–154 MiB。

'''+tables[6]+'\n\n'+remap(section('### 3.4').split('\n\n')[3])+'\n\n'+image(6,'figure6_full_hourly')+'\n\n'+remap(section('### 3.4').split('\n\n')[-1])+'''

#### 3.3.4 真实数据的CPU/GPU对照

'''+remap(section('### 3.6').split('\n\n')[0])+'\n\n'+tables[8]+'\n\n'+remap(section('### 3.6').split('\n\n')[2])+'\n\n'+image(7,'figure7_device_comparison')+'\n\n'+remap(section('### 3.6').split('\n\n')[-1])+'\n\n'

tail=old[old.index('## 4 讨论'):]
tail=remap(tail)
tail=tail.replace('表5的500分析单位双指标对照中','表6的500分析单位双指标对照中')
tail=tail.replace('表5的单工作进程R比较中','表6和表9的单工作进程R比较中')
tail=tail.replace('补充并行比较进一步显示','按合成输入与SICdb分组的补充并行比较进一步显示')
tail=tail.replace('其软件贡献体现在统计计算的组织方式、计算效率及可执行的模型规模。','其软件贡献体现在统计计算的组织方式、计算效率及可执行的模型规模。合成数值参照、已知类别恢复和非线性诊断先评价模型输出与搜索质量；公开规模和设备实验再量化计算负载；SICdb小时级应用展示真实输入上的完整工作流。')
# Give the discussion the same public-to-real order without dropping the original motivation.
paras=tail.split('\n\n')
for i,p in enumerate(paras):
    if p.startswith('全量 SICdb 小时级输入包含'):
        paras[i]='表6的500分析单位双指标原对照中，FastLCMM约82秒完成拟合，单工作进程R约1,776秒；两端收敛、分类一致，绝对BIC差小于0.001。新增起点8进程R参照将该组时间比降至5.37，而单指标任务由并行R更快完成。公开四指标规模基准进一步给出31.50分钟拟合链和2.04的同起点CPU/GPU比。SICdb小时级输入含6,017次住院、237,249行和4指标，FastLCMM在消费级笔记本GPU上完成K=2–5及一次一类初始化，累计约25.9分钟。这些结果从可公开生成输入延伸至真实数据，体现软件支持反复模型比较的实际用途。'
tail='\n\n'.join(paras)
tail=tail.replace('真实小时级四指标任务展示了完整模型链的时间与资源需求。','公开合成规模任务展示了候选拟合与同起点设备性能，真实小时级四指标任务进一步展示完整模型链的时间与资源需求。')
tail=tail.replace('表图重建入口从汇总 CSV 生成图表；','新编号及拆分表的来源记录于 `paper/tables/validation_20261023_structured/STRUCTURE_MAP.json`；新增公开基准的源CSV另位于 `replication/evidence`。表图重建入口按正文顺序从汇总CSV生成图1–7；')

new=head+results+tail
# The old introduction's software figure stays at the original position.
new=new.replace('../figures/validation_20261023_concise/figure1_workflow.png','../figures/validation_20261023_structured/figure1_workflow.png')
newtables=re.findall(r'^\|.*(?:\n\|.*)*',new,re.M)
assert len(newtables)==13,len(newtables)
assert '### 3.7' not in new and '#### 3.3.4' in new
assert all(f'表{i}：' in new for i in range(1,14))
assert all(f'图{i}：' in new for i in range(1,8))
public_results=new[new.index('### 3.1'):new.index('### 3.3')]
assert '| SICdb双指标 |' not in public_results
assert '| 3 | 3,295.185 |' not in public_results
# Cross-references explaining intentionally matched scale are allowed; actual
# SICdb endpoint rows must occur only in the real-data results group.

T.mkdir(parents=True,exist_ok=True)
mapping={1:[1],2:[2],3:[3],4:[4],5:[6,9],6:[10],7:[11],8:[5],9:[12],10:[13]}
checks=[]
for oldnumber,targets in mapping.items():
    before=tables[oldnumber-1].splitlines()[2:]
    after=[line for target in targets for line in newtables[target-1].splitlines()[2:]]
    missing=Counter(before)-Counter(after)
    assert not missing,(oldnumber,missing)
    checks.append(dict(old_table=oldnumber,new_tables=targets,original_rows_retained=True))
def subset_csv(source,dest,predicate):
    records=readcsv(source)
    selected=[r for r in records if predicate(r)]
    with dest.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(selected)
    return len(selected)
serial=ROOT/'paper/tables/validation_20261013/historical_table9_contemporaneous_R.csv'
assert subset_csv(serial,T/'table6_public_serial_timing.csv',lambda r:r['task'].startswith('R_n500_'))==2
assert subset_csv(serial,T/'table9_sicdb_serial_timing.csv',lambda r:r['task']=='R_sicdb_n50_core2')==1
assert subset_csv(E/'SUPPLEMENT_S3_R_PARALLEL.csv',T/'tableS2_public_R_parallel.csv',lambda r:r['state']=='completed' and r['method']!='sicdb_core2')==5
assert subset_csv(E/'SUPPLEMENT_S3_R_PARALLEL.csv',T/'tableS3_sicdb_R_parallel.csv',lambda r:r['state']=='completed' and r['method']=='sicdb_core2')==2
OUTPUT.write_text(new,encoding='utf-8')
record=dict(version='v7 structured',source=str(SOURCE.relative_to(ROOT)),source_sha256=sha(SOURCE),
 output=str(OUTPUT.relative_to(ROOT)),output_sha256=sha(OUTPUT),table_row_preservation=checks,
 main_tables=13,main_figures=7,main_section_order=['3.1 synthetic correctness and search','3.2 synthetic performance and scale','3.3 SICdb hourly application'],
 old_to_new_figures={1:1,2:2,3:3,4:6,5:5,6:7},
 promoted={'old_supplement_table_S1':'main_table7','old_supplement_table_S2':'main_table8','old_supplement_figure_S1':'main_figure4'},
 supplement=dict(S1='CPU reproduction acceptance',S2='public R parallel',S3='SICdb R parallel'),
 source_numeric_files={str(p.relative_to(ROOT)):sha(p) for p in sorted((ROOT/'paper/tables/validation_20261013').glob('*.csv'))},
 new_aggregate_sources={str(p.relative_to(ROOT)):sha(p) for p in sorted(E.glob('SUPPLEMENT_*.csv'))},
 new_fit_jobs=0,R_jobs=0,actual_elapsed_sec=time.perf_counter()-started)
(T/'STRUCTURE_MAP.json').write_text(json.dumps(record,ensure_ascii=False,indent=2),encoding='utf-8')
supp='''# FastLCMM 中文补充材料

公开数值复现、合成数据R并行参照与SICdb并行参照

## S1 公开输入与CPU复现验收

从原生成程序重建14份模型参照输入及9份已知类别模拟输入，拟合基础列与原输入在绝对及相对容差$10^{-12}$内一致。真值标签不进入拟合器；R参考输出与新Fast运行分别标记。正文表3、4及图3的对应终点在CPU完成验收，代表档另显式隐藏CUDA。

| 验收组 | 覆盖 | 实际时间 | 结果 |
| --- | --- | --- | --- |
| 公开模型数值参照 | 小样本8项＋N=500五项 | 649.94秒，13任务合计进程时间 | 13/13通过 |
| 四指标真值模拟 | 9份数据、30候选 | 1217.85秒，整组墙钟时间 | 30/30复算通过；9/9恢复生成K，所选ARI=1 |
| CPU代表性默认档 | 入门例、8项小样本、1项中规模、1份模拟的3候选 | 208.24秒，整档墙钟时间，不含安装 | 完整通过；GPU对进程不可见 |

补充表S1：公开数值复现验收。13项参照和30候选分成两组完成，不将两组之和称为一次完整入口实测。代表档峰值进程树RSS约1.268 GiB。新设备纯CPU轮子的全新安装和运行仍待独立验收；作者本机隐藏GPU的测试不替代新设备验收。

CPU模拟候选BIC相对原记录最大绝对差2.059096e-9，最大绝对总score为4.801625e-5。全部数值、输入哈希、seed和源码校验值随公开CSV/JSON提供，清单区分原始运行与新增运行。

## S2 合成数据的R并行参照

单指标linear：N=500、L=11,752、M=1；双指标linear–linear：N=500、L=11,766、M=2。全部K=2、50起点，R初始化100/试搜10/最终100。模型内nproc组保持起点串行，起点cl组保持nproc=1，两组不嵌套。

'''
headers=['输入/N','R设置','R流程秒','Fast秒','R/Fast','平均试搜秒','R/Fast conv','ΔBIC','ARI']
def parallel_table(method_real):
    rows=[]
    for r in parallel:
        if r['state']!='completed' or (r['method']=='sicdb_core2')!=method_real:continue
        label={'lcmm_linear':'合成linear','mult_linear_linear':'合成linear–linear','sicdb_core2':'SICdb双指标'}[r['method']]
        rows.append([label+'/'+str(int(float(r['N']))),('nproc=' if r['parallel_type']=='model' else 'cl=')+r['workers'],
            f"{float(r['workflow_sec']):.2f}",f"{float(r['Fast_new_workflow_sec']):.2f}",f"{float(r['new_paired_Fast_speed_ratio']):.2f}",
            f"{float(r['mean_pilot_elapsed_sec']):.2f}",'1/1',f"{float(r['delta_BIC_Fast_minus_R']):.6f}",f"{float(r['ARI_R']):.3f}"])
    return table([headers,['---']*len(headers)]+rows)
supp+=parallel_table(False)+'''

补充表S2：公开合成输入的新配对计时。ΔBIC=Fast−R。所有时间为对应新运行，不代入旧GPU秒数；Fast采用正文表6对应的10月5日源码归档。单指标起点并行R更快，双指标Fast更快，按各配置实测报告。

R模型seed分别为20260719和20260613；两项Fast沿原协议seed=13。平均试搜秒为实际试搜调用耗时的算术均值，不用流程时间除以起点数。每配置一次运行，完成终点均两端conv=1、ARI=1、绝对BIC差<0.001。

## S3 SICdb小规模输入的R并行参照

输入为50次住院、1,872行和2指标，二次时间、共同随机截距、linear链接，K=2、5起点。R初始化100/试搜10/最终100；与正文表9的原串行输入及模型相同，新增并行配置独立列出。

'''+parallel_table(True)+'''

补充表S3：SICdb小规模输入的新配对计时。ΔBIC=Fast−R。两端conv=1、ARI=1、绝对BIC差<0.001。R及Fast seed均为20260703；Fast采用正文表9对应的10月5日源码归档。住院级后验与拟合对象不公开，具备独立访问资格者可在本地运行协议。

## S4 计时、版本与资源预检

R使用4.5.1、lcmm 2.2.2。R流程时间含初始化、集群启动、逐调用保存及末端对象/后验导出，排除包加载和集群关闭。Fast按对应原驱动的完整模型流程计时，包含运行中检查点；SICdb行止于模型返回，排除末端汇总及后验导出。两端进程总墙钟和具体源码哈希另留存。原生gridsearch的cl采用集群RNG流，不声称与串行拥有逐位相同的初始向量。

三项nproc=16配置均在启动前估计进程树内存约4.02 GiB，超过本轮声明的3 GiB预算，因此未启动，无16进程拟合耗时。该记录不归为模型不收敛，不作为后续必补配置。本轮仅报告已测配置，不声称R全局最佳并行设置。

公开规模及公开CPU/GPU实验已列正文第3.2.2–3.2.3节（表7、8和图4），此处提供分组的复现及并行细节；原汇总CSV文件名保留以维持结果追溯，不按旧S编号解释新版正文。
'''
(BASE/'manuscript_supplement_zh_v7_structured_20261023.md').write_text(supp,encoding='utf-8')
print(json.dumps(dict(output=str(OUTPUT),tables=13,figures=7,original_table_rows_retained=True,new_fit_jobs=0,seconds=record['actual_elapsed_sec']),ensure_ascii=False))
