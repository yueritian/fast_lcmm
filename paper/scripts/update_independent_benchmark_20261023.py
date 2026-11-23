"""Promote completed, independently audited new public results into a new draft.

Never edits prior manuscript versions, original result CSVs or model modules.
"""
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import re
import time

ROOT = Path(__file__).resolve().parents[2]
p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--run', type=Path, required=True)
a = p.parse_args()
run = a.run.resolve()
started = time.perf_counter()
load = lambda p: json.loads(p.read_text(encoding='utf-8-sig'))
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
summary = load(run / 'RUN_SUMMARY.json')
assert summary['state'] == 'completed' and summary['model_source_unchanged']
manifest = load(run / 'input/MANIFEST.json')
assert (manifest['subjects'], manifest['rows'], manifest['generated_classes']) == (6000, 240000, 4)
assert manifest['clinical_records_used'] is False
assert sha(Path(manifest['input'])) == manifest['input_sha256']
scale = []
for k in range(1, 6):
    r = load(run / f'scale/K{k}/RESULT.json')
    v = load(run / f'scale/K{k}/VERIFIED.json')
    s = load(run / f'scale/jobs/K{k}/status.json')
    assert r['conv'] == 1 and v['audit_pass'] and (r['N'], r['L'], r['M']) == (6000, 240000, 4)
    scale.append(dict(K=k, N=r['N'], L=r['L'], M=r['M'], fit_sec=r['fit_elapsed_sec'],
        conv=r['conv'], BIC=r['BIC'], max_abs_total_score=v['max_abs_original_total_score'],
        min_class_n=min(r['diagnostics']['hard_class_counts']),
        RSS_GiB=s['peak_rss_bytes'] / 2**30,
        GPU_MiB=r['gpu_peak_allocated_bytes'] / 2**20,
        audit_pass=v['audit_pass'], seed=manifest['seed'], input_sha256=manifest['input_sha256']))
d = load(run / 'device/DEVICE_COMPARISON.json')
assert d['both_audits_pass'] and d['identical_starts'] and d['ARI'] == 1
for device in ('cpu', 'cuda'):
    assert load(run / f'device/{device}/RUN_SUMMARY.json')['conv'] == 1
device_row = dict(N=6000, L=240000, M=4, K=2, starts=5, seed=manifest['seed'],
    input_sha256=manifest['input_sha256'], **d)
evidence = ROOT / 'replication/evidence'
def savecsv(name, rows):
    path = evidence / name
    if path.exists(): raise ValueError('New evidence already exists: ' + str(path))
    with path.open('w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    return path
sc = savecsv('PUBLIC_SCALE_INDEPENDENT_20261023.csv', scale)
dc = savecsv('PUBLIC_DEVICE_INDEPENDENT_20261023.csv', [device_row])
acceptance = dict(protocol=load(run / 'PREDECLARED_PROTOCOL.json'),
    run_summary=summary, input_generation=load(run / 'input/RUN_SUMMARY.json'),
    scale_checks=[load(run / f'scale/K{k}/VERIFIED.json') for k in range(1,6)],
    device_checks={key:load(run / f'device/{key}/VERIFIED.json') for key in ('cpu','cuda')},
    device_comparison=d, clinical_records_used=False)
(evidence / 'PUBLIC_INDEPENDENT_ACCEPTANCE_20261023.json').write_text(
    json.dumps(acceptance,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
text = (ROOT / 'paper/manuscript/manuscript_zh_v7_structured_20261023.md').read_text(encoding='utf-8')
old = text
chain = sum(r['fit_sec'] for r in scale)
minutes = chain / 60
best = min(scale, key=lambda r: r['BIC'])['K']
def once(before, after):
    global text
    assert text.count(before) == 1, before
    text = text.replace(before, after, 1)
once('公开生成的6,017单位、237,249行四指标数据完成一至五类别拟合链，用时31.50分钟；同五起点CPU/GPU时间比为2.04。',
     f'公开生成的6,000单位、240,000行四指标数据完成一至五类别拟合链，用时{minutes:.2f}分钟；同五起点CPU/GPU时间比为{d["cpu_over_gpu"]:.2f}。')
begin = text.index('为使公开性能基准与第2.6节')
end = text.index('\n\n同实现设备比较', begin)
text = text[:begin] + ('公开大规模实验独立预设N=6,000、L=240,000和M=4。每单位观测行数先从12–73的离散均匀分布抽取，再随机增减至预设总行数；各单位从0–72整数小时中无放回抽取观测时点。实际每单位中位40行、范围12–71。生成机制设四类二次轨迹、共同Gaussian随机截距及指标特异误差，seed=20261023。四类生成比例为0.4、0.3、0.2、0.1，随机截距标准差0.6；各指标线性载荷及误差标准差由公开生成程序固定。指标按全体观测的样本均值和标准差标准化，时间缩放为Time/72；生成过程不读取SICdb记录。先拟合K=1（1起点/预算80），再顺序拟合K=2–5（每K为20起点/外层50），显式使用前一步保存模型并保留替代局部解。生成机制、seed、输入校验值和搜索预算均在拟合前固定。') + text[end:]
for name in ('公开规模顺序拟合', '公开规模CPU/GPU搜索'):
    before = next(line for line in text.splitlines() if line.startswith('| ' + name + ' |'))
    once(before, before.replace('6,017 | 237,249', '6,000 | 240,000'))
begin = text.index('#### 3.2.2 ')
end = text.index('### 3.3 ', begin)
rows = ['| K | 步骤秒 | BIC | 最大绝对总score | 最小类n | RSS GiB | GPU MiB |',
        '| --- | --- | --- | --- | --- | --- | --- |']
for r in scale:
    rows.append(f'| {r["K"]} | {r["fit_sec"]:.2f} | {r["BIC"]:.3f} | {r["max_abs_total_score"]:.2e} | {r["min_class_n"]} | {r["RSS_GiB"]:.3f} | {r["GPU_MiB"]:.1f} |')
times = '、'.join(f'{r["fit_sec"]:,.2f}' for r in scale[1:])
lo, hi = min(r['RSS_GiB'] for r in scale), max(r['RSS_GiB'] for r in scale)
glo, ghi = min(r['GPU_MiB'] for r in scale), max(r['GPU_MiB'] for r in scale)
candidate_note = f'K=5最小硬分类为{scale[-1]["min_class_n"]}个单位，其BIC' + ('高于' if scale[-1]['BIC'] > scale[-2]['BIC'] else '低于') + 'K=4；预设候选均保留。'
block = f'''#### 3.2.2 大规模公开合成基准

公开输入包含6,000个分析单位、240,000行和4指标，每单位中位40行。K=1–5均收敛并通过原始行独立复算，K=2–5步骤时间为{times}秒；含一次K=1初始化的累计拟合时间为{chain:,.2f}秒，即{minutes:.2f}分钟。候选网格内BIC最低为K={best}，生成类别数为4（表7）。

''' + '\n'.join(rows) + f'''

表7：独立生成的大规模公开四指标输入顺序拟合。N=6,000、L=240,000，GPU float64、CPU单线程，seed=20261023。K=1为一次初始化；K=2–5各20起点/外层50，顺序使用较低K结果并保留替代解。步骤时间不含数据生成及独立状态复算。

进程树RSS峰值约{lo:.2f}–{hi:.2f} GiB，GPU分配峰值约{glo:.0f}–{ghi:.0f} MiB（含K=1）。{candidate_note}图4概括步骤时间、相对BIC及最小类别规模。

![图4](../figures/validation_20261023_independent/figure4_public_scale.png)

图4：独立生成的大规模公开合成基准。a为各K步骤拟合时间，b为相对于网格最小值的BIC差，c为最小硬分类规模。生成类别数为4，预设候选全部保留。

#### 3.2.3 同起点CPU/GPU比较

相同公开输入上的五起点搜索，CPU为{d['cpu_sec']:.2f}秒、GPU为{d['gpu_sec']:.2f}秒，CPU/GPU={d['cpu_over_gpu']:.2f}。两端ARI={d['ARI']:.0f}、绝对BIC差{d['absolute_BIC_difference']:.2e}，并分别通过保存状态独立复算（表8）。

| N | L | M | K/起点 | CPU秒 | GPU秒 | CPU/GPU | 绝对ΔBIC | ARI |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 6,000 | 240,000 | 4 | 2/5 | {d['cpu_sec']:.2f} | {d['gpu_sec']:.2f} | {d['cpu_over_gpu']:.2f} | {d['absolute_BIC_difference']:.2e} | {d['ARI']:.3f} |

表8：公开合成输入的同实现设备对照。float64、宿主CPU16线程，共享K=1模型，外层预算50，逐元素重放相同五个实际初始向量。单对CPU后GPU计时，输入准备及K=1排除在搜索时间之外，保存/重放I/O计入。

'''
text = text[:begin] + block + text[end:]
once('公开四指标规模基准进一步给出31.50分钟拟合链和2.04的同起点CPU/GPU比。',
     f'独立生成的公开四指标规模基准进一步给出{minutes:.2f}分钟拟合链和{d["cpu_over_gpu"]:.2f}的同起点CPU/GPU比。')
text = text.replace('../figures/validation_20261023_structured/', '../figures/validation_20261023_independent/')
once('新增公开基准的源CSV另位于 `replication/evidence`。',
     '独立公开基准采用 `replication/evidence/PUBLIC_SCALE_INDEPENDENT_20261023.csv` 和 `PUBLIC_DEVICE_INDEPENDENT_20261023.csv`。输入由 `replication/make_large_synthetic_data.py` 独立生成。')
old_tables = re.findall(r'^\|.*(?:\n\|.*)*', old, re.M)
new_tables = re.findall(r'^\|.*(?:\n\|.*)*', text, re.M)
assert len(old_tables) == len(new_tables) == 13
for i in range(13):
    if i not in (1, 6, 7): assert old_tables[i] == new_tables[i], i + 1
old_protocol = [l for l in old_tables[1].splitlines() if not l.startswith('| 公开规模')]
new_protocol = [l for l in new_tables[1].splitlines() if not l.startswith('| 公开规模')]
assert old_protocol == new_protocol
md = ROOT / 'paper/manuscript/manuscript_zh_v8_independent_20261023.md'
assert not md.exists()
md.write_text(text, encoding='utf-8')
supp = ROOT / 'paper/manuscript/manuscript_supplement_zh_v8_independent_20261023.md'
supp.write_text((ROOT / 'paper/manuscript/manuscript_supplement_zh_v7_structured_20261023.md').read_text(encoding='utf-8').replace(
    '公开规模及公开CPU/GPU实验已列正文', '独立生成的6,000单位、240,000行公开规模及同输入CPU/GPU实验已列正文'), encoding='utf-8')
provenance = dict(input_manifest=manifest, input_sha256=manifest['input_sha256'],
    random_seed=manifest['seed'], actual_elapsed_sec=summary['actual_elapsed_sec'],
    fit_chain_sec=chain, grid_min_BIC_K=best, all_five_scale_audits_pass=True,
    device=d, model_source_unchanged=True, source_run=str(run),
    aggregate_files={sc.name: sha(sc), dc.name: sha(dc)},
    unchanged_v7_main_tables=[i for i in range(1,14) if i not in (2,7,8)],
    unchanged_protocol_rows_except_two_public_scale_rows=True,
    old_version_retained=True, R_jobs=0, assembly_elapsed_sec=time.perf_counter()-started)
target = ROOT / 'paper/tables/validation_20261023_independent'
target.mkdir(exist_ok=False)
(target / 'NEW_BENCHMARK_PROVENANCE.json').write_text(json.dumps(provenance,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
report = f'''# FastLCMM 独立大规模公开合成基准修订

## 决策与范围

按作者确认，将正文第3.2.2–3.2.3节改用独立预设规模的新公开合成数据；结果章仍按合成正确性、合成性能、SICdb真实应用排列。本轮不启动R，不重跑SICdb，不修改模型源码。旧v7稿、旧公开基准CSV、旧图及旧复现包完整保留。

## 拟合前固定的设计

- N=6,000、L=240,000、M=4，seed=20261023；生成类别数4，比例0.4/0.3/0.2/0.1。
- 每单位行数从12–73整数均匀抽取后随机调整至总行数；实际中位40行，范围12–71。0–72整数小时内无放回抽取观测时点；不读取SICdb，不匹配其精确N、L或中位行数。
- 类别特异二次轨迹、共同Gaussian随机截距（标准差0.6）、四指标载荷及误差由生成程序固定，指标全局标准化。
- GPU float64，K1为一次起点/预算80；K2–5各20起点/外层50，按保存的前一步结果扩展并保留替代局部解。
- 设备比较为K2五起点/外层50，共享CPU K1；CPU后GPU一对计时，逐元素重放优化前的相同五个初始向量，宿主CPU16线程。
- 输入SHA256：`{manifest['input_sha256']}`。协议在拟合前写入`PREDECLARED_PROTOCOL.json`，不依据新输出调参或替换随机种子。

## 新实验结果

''' + '\n'.join(rows) + f'''

五个模型均conv=1，原始行似然、总score、观测信息及后验独立复算通过。网格最低BIC为K={best}。{candidate_note}

拟合链合计{chain:.2f}秒（{minutes:.2f}分钟），不含生成和独立复算。设备CPU为{d['cpu_sec']:.2f}秒、GPU为{d['gpu_sec']:.2f}秒，CPU/GPU={d['cpu_over_gpu']:.4f}；绝对BIC差{d['absolute_BIC_difference']:.6e}，ARI={d['ARI']}，五个实际起点逐元素一致，两端独立复算通过。含生成、加载、模型、状态复算和监控的整轮控制器墙钟为{summary['actual_elapsed_sec']:.2f}秒；该值与稿中拟合计时分开。

## 新旧对照

| 项目 | v7旧公开基准 | v8独立公开基准 |
|---|---|---|
| 单位数/行数/指标数 | 6,017 / 237,249 / 4 | 6,000 / 240,000 / 4 |
| 每单位中位行数 | 30 | 40 |
| K1–5拟合分钟 | 31.50 | {minutes:.2f} |
| CPU/GPU同五起点时间比 | 2.0401 | {d['cpu_over_gpu']:.4f} |
| 原始行独立复算 | 五个K均通过 | 五个K均通过 |
| 生成数据是否含SICdb记录 | 否 | 否 |

数据改变后拟合问题也改变，新旧BIC不作跨数据集优劣比较，耗时差也不解释为代码性能改进。旧基准仍作为历史结果保留；新版正文使用新数据对应的新数值，不混用两轮时间、BIC、内存或分类。

## 稿件及复现材料

更新摘要、第2.5.2节、表2两行公开协议、第3.2.2–3.2.3节、表7/8、图4、第4.1节及可用性说明；其他10张正文表逐字保留，表2其余行保留，SICdb全部结果保留。原13份CSV和20个模型模块另通过保留性核验。图1–3及图5–7保持对应旧图PNG哈希。

新生成入口为`replication/make_large_synthetic_data.py`；`run_large_synthetic_revision.py`串行执行生成、规模链及设备对照，阶段日志、每K起点检查点、模型和失败原因分别落盘。公开数值及新图形输入位于`replication/evidence/PUBLIC_SCALE_INDEPENDENT_20261023.csv`和`PUBLIC_DEVICE_INDEPENDENT_20261023.csv`。旧`make_surrogate_data.py`和旧CSV继续保留用于复现旧稿。

独立新设备完整安装与拟合验收、作者信息和英文JSS稿仍按原计划处理；本轮本机运行不代替新设备验收。原有R未收敛/预算未完成及真实高K终点差异的报告状态未变。
'''
(ROOT / 'paper/revisions/FastLCMM_独立合成基准修订与验收_20261023.md').write_text(report,encoding='utf-8')
reply = (ROOT / 'paper/revisions/FastLCMM_五项外审意见_逐条回复_结构修订_20261023.md').read_text(encoding='utf-8')
reply = reply.replace('（结构修订版）', '（独立合成基准修订版）', 1)
intro = reply.split('\n\n')[1]
reply = reply.replace(intro, '对应正式中文稿v8“独立合成修订”。继续采用合成正确性、合成性能、SICdb真实应用三个层次；本轮仅重新生成并拟合公开规模基准及同输入CPU/GPU对照，替换其正文表7/8、图4及相关文字。R、SICdb和其他合成终点未重跑，旧稿及旧结果保留。', 1)
b = reply.index('另以seed=20261023')
e = reply.index('\n\n真实SICdb结果', b)
reply = reply[:b] + f'''本版公开规模输入独立预设N=6,000、L=240,000、M=4、seed=20261023，四类二次轨迹、共同Gaussian随机截距和指标特异误差。每单位观测行数初始取12–73整数均匀分布后随机调整总行数，实际中位40行，不匹配SICdb的精确规模或中位行数。生成程序不读取SICdb记录；协议及输入校验值在拟合前保存，不依据输出调整种子或预算。

新公开规模K=1–5均收敛并通过独立复算，拟合链{minutes:.2f}分钟，网格最低BIC为K={best}、生成类别数4；{candidate_note}正文表7/图4均使用新数据的新结果。公开同五初始向量设备比较为CPU{d['cpu_sec']:.2f}秒、GPU{d['gpu_sec']:.2f}秒，CPU/GPU={d['cpu_over_gpu']:.2f}、ARI=1、绝对BIC差{d['absolute_BIC_difference']:.2e}，两端检查通过，列正文表8。旧N=6,017公开基准及旧同起点对照保留为历史记录，不混入新版结果。''' + reply[e:]
reply = reply.replace('原六图及公开规模图按新编号重绘，PNG与对应旧图完全一致。正文保留29条文献和42个原生数学对象，当前21页；补充材料2页、3表。',
    '图1–3及图5–7保持原PNG哈希，图4依据新公开规模结果重绘。正文保留29条文献和42个原生数学对象；正文及补充材料页数以新版排版验收记录为准。')
reply = reply.replace('原20模型模块及13份数值CSV保持哈希；此次无R或其他拟合。新结构包按新版图表组织，旧版本包保留。',
    '原20模型模块及13份数值CSV保持哈希；本轮无R拟合，新增公开规模K1–5、设备共享K1及CPU/GPU K2共8次模型调用。新公开CSV单独命名，旧版本包保留。')
reply = reply.replace('公开K=5出现7单位小类别且BIC高于K=4。',
    f'原公开基准K=5出现7单位小类别且BIC高于K=4，该事实仍在历史结果中；新版独立公开基准K=5最小类别为{scale[-1]["min_class_n"]}单位。')
reply = reply.replace('文件名含“结构修订”；完整重排核验为 `FastLCMM_结构重排与数值保留核验_20261023.md`。',
    '文件名含“独立合成修订”；本轮完整验收为 `FastLCMM_独立合成基准修订与验收_20261023.md`，原结构映射继续保留。')
(ROOT / 'paper/revisions/FastLCMM_五项外审意见_逐条回复_独立合成修订_20261023.md').write_text(reply,encoding='utf-8')
readme_path = ROOT / 'replication/README.md'
readme = readme_path.read_text(encoding='utf-8')
readme = readme.replace('## Acceptance on 2026-10-23', '## Acceptance on 2026-10-23–24', 1)
readme = readme.replace('**v7 structured revision**', '**v8 independent synthetic revision**')
readme = readme.replace('Table/figure positions changed;\nmodel source and numerical results did not.',
    'The v7 section order is retained. Table7/Figure4 and Table8 now use the new independent\n6,000-unit/240,000-row public design; other experimental results and model source are unchanged.')
readme = readme.replace('31.50 min total fitting. Public same-five-start CPU/GPU ratio: 2.04012.',
    f'{minutes:.2f} min total fitting. Public same-five-start CPU/GPU ratio: {d["cpu_over_gpu"]:.5f}.')
readme = readme.replace('checks are in `paper/tables/validation_20261023_structured/STRUCTURE_MAP.json`.',
    'checks are in `paper/tables/validation_20261023_structured/STRUCTURE_MAP.json`;\nnew public-result provenance is in `paper/tables/validation_20261023_independent/NEW_BENCHMARK_PROVENANCE.json`.')
readme = readme.replace('python replication/make_surrogate_data.py --out ../public_scale_input',
    'python replication/make_large_synthetic_data.py --out ../public_scale_input')
readme = readme.replace('The default generation has N=6,017, L=237,249, four continuous outcomes, integer\nhour times within 0–72, and median 30 rows per subject.',
    'The current independent design has N=6,000, L=240,000, four continuous outcomes,\ninteger hour times within 0–72, and median 40 rows per subject (observed range12–71).\nLengths are initially discrete-uniform12–73 and randomly adjusted to the fixed total.\nIt does not match SICdb dimensions or its median follow-up. The earlier size-matched\ngenerator `make_surrogate_data.py` and its aggregate CSVs remain historical materials.')
readme = readme.replace('Current manuscript coverage (v7 numbering)', 'Current manuscript coverage (v8; same numbering as v7)')
readme = readme.replace('The figure entry rebuilds Figures1–7 in v7 order by default. `--layout legacy`',
    'The figure entry rebuilds Figures1–7 with the v8 independent public input by default.\n`--layout structured` selects the previous v7 public input; `--layout legacy`')
readme += '\n## Independent large benchmark update\n\nThe current Table7/Figure4 and Table8 source CSVs are `evidence/PUBLIC_SCALE_INDEPENDENT_20261023.csv` and `evidence/PUBLIC_DEVICE_INDEPENDENT_20261023.csv`. Protocol, software versions, independent audits and exact input checksum are in `evidence/PUBLIC_INDEPENDENT_ACCEPTANCE_20261023.json`. The old `SUPPLEMENT_S1_PUBLIC_SCALE.csv` and `SUPPLEMENT_S2_PUBLIC_DEVICE.csv` describe the prior dataset only. Run `python replication/run_large_synthetic_revision.py --out NEW_DIRECTORY` for the complete new GPU scale chain followed by the CPU/GPU pair, or generate with `make_large_synthetic_data.py` and invoke the individual entries above. The complete controller uses CUDA and a3600-second timeout per process; CPU-only users can run the scale entry explicitly with `--device cpu`. Completed outputs and logs remain after failure.\n'
readme_path.write_text(readme,encoding='utf-8')
guide_path = ROOT / 'replication/新设备复现指南_20261023.md'
guide = guide_path.read_text(encoding='utf-8')
guide = guide.replace('当前稿件为结构修订v7', '当前稿件为独立合成修订v8')
guide = guide.replace('；历史归档计划和原始CSV文件名保持不变。',
    '；本版表7/8及图4改用6,000单位、240,000行的新公开合成输入，来源另见 `paper/tables/validation_20261023_independent/NEW_BENCHMARK_PROVENANCE.json`。历史归档计划和原始CSV文件名保持不变。',1)
guide = guide.replace('七张PNG均与对应旧图哈希相同。加 `--layout legacy` 可重绘上版六图。',
    '图1–3及图5–7与对应旧图哈希相同，图4按新公开基准重建。加 `--layout structured` 可重绘v7七图，`--layout legacy` 可重绘v6六图。')
guide = guide.replace('replication/make_surrogate_data.py --out ../public_scale_input',
    'replication/make_large_synthetic_data.py --out ../public_scale_input')
guide = guide.replace('N=6,017、L=237,249、M=4、小时级、中位30行',
    'N=6,000、L=240,000、M=4、小时级、中位40行，独立预设规模、不匹配SICdb精确维度')
guide = guide.replace('作者GPU拟合链31.50分钟', f'作者GPU拟合链{minutes:.2f}分钟')
guide_path.write_text(guide,encoding='utf-8')
print(json.dumps(provenance,ensure_ascii=False))
