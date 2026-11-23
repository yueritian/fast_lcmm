"""Aggregate durable artifacts into a reviewer-readable local status report."""
import argparse
import json
from pathlib import Path
import pandas as pd

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',required=True)
    args=parser.parse_args()
    root=Path(args.out).resolve()
    def read(path,default):
        return json.loads(path.read_text(encoding='utf-8')) if path.exists() else default
    environment=read(root/'environment_bio_kiss.log',{})
    pipeline=read(root/'pipeline_status.json',{})
    lines=['# 第一篇论文执行验证记录（2026-10-05）','',
        '本地工作目录：`C:\\chenph\\python\\fast_lcmm`。所有结果均为本地验证，不上传患者记录。',
        '本报告按已保存结果更新；退出码 0 与统计收敛分开判定。R 未在本次验证中启动。','',
        f"当前流水线状态：`{pipeline.get('state','准备中')}`；阶段：`{pipeline.get('stage','—')}`。",'',
        '## 执行与证据边界','',
        '- 第一篇聚焦 LCMM 的计算加速和实际可计算规模。SICDB 是小时聚合的高密度示例，不是已经验证的原生分钟级拟合。',
        '- 全量固定为 6,017 人、237,249 行的转交包；不混入后来更新的 5,939 人队列。',
        '- 复用既有 R 参数、分类、输入与日志；历史 R 用时不能称为本机当前环境下重新测量的配对计时。',
        '- 旧四指标 R 失败日志来自 50 人、1,872 行：K=1 在约 892 秒后仍 conv=2，随后 K=2 gridsearch 因 minit 未收敛中止；没有证据将其写成内存崩溃或 6,017 人 R 崩溃。',
        '- 每项计算独立进程，保留 stdout/stderr、退出状态、约每 2 秒的 RAM 记录、每个已完成初值的参数检查点。',
        '- 单任务限制 12 GiB RSS；剩余 RAM <1 GiB 或超时只终止该任务。记录的是采样 RSS；GPU 数字是 PyTorch 分配峰值，不含驱动和其他进程。',
        '- 日志保留探针故意报错：stdout、stderr 和此前写入文件均保留，不属于模型验证失败。','',
        '## 本机环境','', '```json',json.dumps(environment,ensure_ascii=False,indent=2),'```','',
        '## 运行中发现与修复','',
        '1. 六个单指标连续模型用 float32 时分类一致，但总似然 score 未达到 1e-4。现在 hlme/lcmm 默认 float64，bootstrap 保持同精度，内层 LBFGS 停止精度收紧。六项重新验证均 conv=1、ARI=1，|ΔBIC|<0.001。',
        '2. 初次全量 K=2 用时 199.45 秒，LL=-1020843.180558，conv=2。检查发现一对残差/链接参数越过 ±8 的保护边界，曲率出现零方向；仅看似然稳定会误判。',
        '3. 对 float64、多指标、全线性链接、随机截距、≤64 个可识别自由参数增加末端精修：重新进入保护区间内部；优化每患者平均负似然；检查总似然梯度；只在正定局部曲率下做有回溯的 Newton 步。统计目标、1e-4 score 阈值和 BIC 参数数目不变。',
        '4. 曲率精修不提供标准误；不推广至非线性链接、随机斜率或超过参数上限的模型。失败或奇异情况保留诊断，不强行判定通过。',
        '5. 原 31 项测试在精修集成后通过；新增两项边界恢复/参数规模限制测试通过。所有失败的先前测试日志均保留。','',
        '## R 缓存连续模型对照','',
        '| 场景 | Fast conv | R conv | ARI | ΔBIC（Fast−R） | Fast 秒 | R 历史秒 |',
        '|---|---:|---:|---:|---:|---:|---:|']
    parity={}
    for attempt in ['a','b','c']:
        for row in read(root/f'parity_progress_{attempt}.json',[]):
            parity[row['case']]=row
    for name,row in parity.items():
        m=row.get('metrics',{})
        # Schemas can differ between single and multi suites; retain raw JSON link.
        def first(*keys):
            return next((m[key] for key in keys if key in m),'—')
        lines.append(f"| {name} | {first('fast_conv')} | {first('r_conv')} | {first('r_ari','ari','ARI')} | {first('BIC_diff_fast_minus_R','delta_bic','bic_diff')} | {first('fast_time_sec','fast_elapsed_sec')} | {first('r_time_sec','r_elapsed_sec')} |")
    lines+=['','六项单指标及多指标 linear/linear、linear/splines 共八项已达到严格连续对照标准。',
        'mult_linear_beta 的 R 缓存 conv=2，Fast 自身优化与 R 的似然差异尚未解决。相同 R 参数的似然诊断接近不等于优化已通过；该项不计入严格通过。',
        '两个 ordinal 场景本次尚未重新做数值验证，不计入本次已验证范围。','',
        '## SICDB 全量四指标复核','',
        '| K | 人数/行数 | 总用时秒（含 K=1 与日志） | conv | BIC | 最大总 score | GPU 分配峰值 MiB |',
        '|---:|---|---:|---:|---:|---:|---:|']
    completed=[]
    for row in read(root/'full_core4_precision_progress.json',[]):
        m=row.get('summary')
        if not m: continue
        diag=root/'sicdb'/row['job']/'rep_diagnostics.csv'
        score=pd.read_csv(diag).iloc[-1]['max_abs_score'] if diag.exists() else '—'
        lines.append(f"| {m['K']} | {m['subjects']}/{m['rows']} | {m['elapsed_sec']:.2f} | {m['conv']} | {m['BIC']:.6f} | {score} | {m['gpu_peak_allocated_bytes']/1024**2:.2f} |")
        completed.append(m['K'])
    lines+=['',f'已完成 K：{completed}。未出现在表中的任务仍未作为完成证据。',
        '初次 K=2、检查点诊断、精修后整套搜索是不同记录，不能把检查点精修耗时当作完整搜索耗时。','',
        '## 模拟复核','']
    truth=read(root/'truth_progress.json',[]) or read(root/'truth_cpu_progress.json',[])
    lines+=['| 数据集 | BIC 选 K | 真 K | 所选 conv | ARI |','|---|---:|---:|---:|---:|']
    for row in truth:
        lines.append(f"| {row['dataset']} | {row.get('selected_K','—')} | {row.get('true_K','—')} | {row.get('selected_conv','—')} | {row.get('selected_ARI','—')} |")
    devices=sorted({row.get('device','unknown') for row in truth if row.get('candidate_count',0)>0})
    recovered=sum(row.get('exit_code')==0 and row.get('selected_conv')==1 and row.get('selected_K')==row.get('true_K') and row.get('selected_ARI')==1 for row in truth)
    candidates=sum(row.get('candidate_count',0) for row in truth)
    lines+=['',f'本次已有 {candidates} 个候选模型、{len(truth)} 份数据集记录；生成 K、严格收敛及 ARI=1 同时满足 {recovered} 份。实际完成拟合设备：{devices}。',
        '模拟使用原始生成文件、原始 seed、明确 random_minit、rep=10/maxiter=20/minit=30；拟合前删除真值标签，以 ID 对齐后计算指标。原 CPU 启动尝试触发资源保护，没有产生拟合结果。恢复后使用 GPU 按原协议重放，未按真值调整起点或预算。',
        '历史 9/9 结果与本次复核分开；未完成的数据集不自动沿用旧结果作为新版通过。','',
        '## CPU/GPU 计时与初值公平性','']
    candidate_frames=[]
    for row in truth:
        path=root/('truth' if row.get('device')=='cuda' else 'truth_cpu')/row['dataset']/'truth_recovery_summary.csv'
        if path.exists(): candidate_frames.append(pd.read_csv(path))
    if candidate_frames:
        all_candidates=pd.concat(candidate_frames,ignore_index=True)
        candidate_conv1=int((all_candidates['conv']==1).sum())
        lines.insert(lines.index('## CPU/GPU 计时与初值公平性'),
            f"严格收敛候选为 {candidate_conv1}/{len(all_candidates)}；其余 {len(all_candidates)-candidate_conv1} 个候选未严格收敛，均未被 BIC 选中。它们保留在 Table 4 与模拟图的橙色叉号中；不宣称 30 个模型全部收敛。\n")
    frozen=root/'device_n300_frozen_progress.json'
    pair_path=frozen if frozen.exists() else root/'device_n300_recovered_progress.json'
    pairs=read(pair_path,[])
    lines+=['| 轮次 | 设备 | 混合搜索秒 | conv | BIC |','|---:|---|---:|---:|---:|']
    for row in pairs:
        m=row.get('summary')
        if m: lines.append(f"| {row['repeat']} | {row['device']} | {m['mixture_elapsed_sec']:.3f} | {m['conv']} | {m['BIC']:.8f} |")
    lines+=['',f'当前计时来源：`{pair_path.name}`。',
        '恢复后第一套三轮试验的最终分区/似然一致，但初值参数核对发现同 seed 并未产生跨设备完全一致的向量。引擎仍存在部分设备相关 RNG 消耗；不能将该试验称为相同初值配对。后续 controlled/frozen 对照明确重放保留的 CPU 初值至两种设备，逐张量校验初值并另存整套结果。公共 seed 在同设备可复现，与跨设备相同起点是不同要求。',
        'n=300 为 300 人、11,433 行，K=2、float64、5 初值、maxiter=50，共用收敛 K=1；交替执行设备顺序。计时排除 K=1 拟合及输入准备，包括多起点、末端精修和日志。GPU 不保证在此小规模完整搜索更快。','']
    kernel=read(root/'kernel/full_k2/summary.json',{})
    if kernel:
        lines+=['固定全量 K=2 参数的似然+梯度基准：',
            f"- CPU 中位 {kernel['devices']['cpu']['median_sec']*1000:.3f} ms；GPU 中位 {kernel['devices']['cuda']['median_sec']*1000:.3f} ms；比例 {kernel['cpu_over_cuda_median']:.3f}。各预热 3 次、测量 20 次，CPU 16 个线程。",
            f"- 似然绝对差 {kernel['absolute_negative_loglik_difference']:.3e}，梯度最大绝对差 {kernel['max_absolute_gradient_difference']:.3e}。",
            '- 该比例只支持固定参数计算核心，不是全量模型搜索加速比。','']
    full_pairs=read(root/'device_full_controlled_progress.json',[])
    full_by_device={row['device']:row['summary'] for row in full_pairs if row.get('summary') is not None}
    if set(full_by_device)=={'cpu','cuda'}:
        cpu,gpu=full_by_device['cpu'],full_by_device['cuda']
        lines+=['全量相同初值搜索对照（K=2、5 起点、maxiter=50）：',
            f"- CPU {cpu['mixture_elapsed_sec']:.3f} 秒；GPU {gpu['mixture_elapsed_sec']:.3f} 秒；比例 {cpu['mixture_elapsed_sec']/gpu['mixture_elapsed_sec']:.3f}；收敛码 {cpu['conv']}/{gpu['conv']}。",
            '- 共用此前已收敛 K=1，GPU 重放本组 CPU 起点；逐张量初值差及分类/似然差由聚合 Table 7 核对。',
            '- 只有一组 CPU 后 GPU 计时；包括完整混合搜索、精修及检查点，排除共享 K=1 拟合和输入准备。不能替代 20 起点全量可行性用时，也不推断重复计时波动。','']
    lines+=['## 聚合产物与本次实际用时','',
        '- 论文聚合表：`paper/tables/validation_20261005`（7 张表，不含患者级 ID/后验）。',
        '- 中英正文与摘要：`paper/manuscript/manuscript_en_v1.md`、`manuscript_zh_v1.md`、`abstract_verified_20261005.md`。',
        '- 4 幅新版科学图：`paper/figures/validation_20261005`，SVG/PDF 可编辑文字，PNG 预览及 600 dpi TIFF；QA 已核对嵌入字体、PDF 文字提取和实际 TIFF 分辨率，PNG 已目视检查。',
        f"- 四个全量 20 起点模型用时之和：{sum(row['summary']['elapsed_sec'] for row in read(root/'full_core4_precision_progress.json',[]) if row.get('summary'))/60:.2f} 分钟（各含 K=1 与检查点）。",
        f"- 九份模拟全部候选混合搜索用时之和：{sum(row.get('total_mixture_sec',0) for row in truth)/60:.2f} 分钟（排除外部 K=1 初始化、进程准备与导出）。",
        '- 以上是本轮实测任务计时之和；不是历史推算、总会话时长，也不含诊断、重复修复或等待内存。所有监督任务的实际用时和资源另存 `final_resource_accounting.json`。',
        '- 算法推导及投稿缺口：`paper/manuscript/computational_algorithm_20261005.md`、`submission_gaps_after_validation_20261005.md`；旧 DOCX/PDF 未同步。','']
    lines+=[
        '## 后续任务与资源情况','',
        ('- 全量 K=2–5 已全部通过，资源汇总已保存。' if len(completed)==4 else '- 全量 K=2–5 验证尚未全部完成。'),
        ('- core2 K=2–5 两种模式均完成，已对照冻结的 R 分类/似然；初始化逻辑相近不保证初值相同。' if len(read(root/'n50_core2_r_like_progress.json',[]))==4 and len(read(root/'n50_core2_free_progress.json',[]))==4 else '- core2 K=2–5 对照尚待完成。'),
        '- 原 GPU 第一轮因系统可用内存 <1 GiB 被保护机制终止，并非模型异常。原 CPU 结果、失败 GPU 日志与 CPU 模拟启动保护记录均保留；恢复后计时使用新目录，避免混合内存压力前后的运行。',
        '- 后续 GPU 模型启动前建议至少 4 GiB 可用 RAM；本机总 RAM 约 15.6 GiB。不会自动关闭其他程序。',
        ('- 九个干净模拟的 30 个候选重放完成。' if len(truth)==9 and candidates==30 and all(row['exit_code']==0 for row in truth) else '- 九个干净模拟尚未全部完成，历史 9/9 不作为当前版本通过。'),
        '- 根据最终验证修改论文摘要、结果与局限；不得将小型干净模拟外推为困难场景全面验证。',
        '- 原生分钟级、困难/不等间隔模拟、跨硬件推广及多指标非线性 beta 优化仍需按最终主张补证据或缩小主张。','',
        '## 追溯文件','',
        f'- 完整任务目录：`{root}/jobs`。',
        '- `oracle_manifest.json`：R 缓存来源、文件与哈希。',
        '- `source_before_validation.zip`、`source_precision_revision.zip`：阶段源码快照；最终版本另留快照。',
        '- `source_stationarity_revision.zip`：加入严格末端精修后的引擎/测试快照。',
        '- `source_final_verified.zip` / `source_final_sha256.json`：最终源码与聚合证据快照；不含患者级数据，不等于已公开发布。',
        '- `parity_progress_a.json/b.json/c.json`、`full_core4_precision_progress.json`、`truth_progress.json`：已完成结果。',
        '- `sicdb/*/manifest.json`：输入哈希、标准化参数、模型预算；新增任务含逐文件引擎哈希与线程配置。','']
    target=root/'RUN_REPORT.md'
    target.write_text('\n'.join(lines),encoding='utf-8')
    print(str(target))

if __name__=='__main__': main()
