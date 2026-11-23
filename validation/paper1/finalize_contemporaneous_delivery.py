"""Update existing Chinese artifacts from completed runs; never refit models."""
from pathlib import Path
import hashlib
import json
import zipfile
from datetime import datetime
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RR = ROOT / 'validation/reports/paper1_R_contemporaneous_20261005'
FAST = ROOT / 'validation/reports/paper1_integrated_20261005'
MANUSCRIPT = ROOT / 'paper/manuscript/manuscript_zh_v2_reviewed_20261005.md'
ABSTRACT = ROOT / 'paper/manuscript/abstract_zh_v2_20261005.md'
REVIEW = ROOT / 'paper/manuscript/peer_review_and_revision_zh_20261005.md'


def main():
    qa = json.loads((RR / 'delivery_QA.json').read_text())
    assert qa['delivery_pass'], 'Final artifact checks must pass before editing'
    summary = json.loads((RR / 'summary.json').read_text())
    full = qa['full_current_Fast_control']
    assert full['subjects'] == 6017 and full['conv'] == 1
    backup = RR / 'manuscript_before_final_delivery.zip'
    if not backup.exists():
        with zipfile.ZipFile(backup, 'x', zipfile.ZIP_DEFLATED) as archive:
            for path in (MANUSCRIPT, ABSTRACT, REVIEW):
                archive.write(path, str(path.relative_to(ROOT)))

    text = MANUSCRIPT.read_text(encoding='utf-8')

    def replace_once(old, new):
        nonlocal text
        assert text.count(old) == 1, f'Unexpected manuscript match: {old[:65]}'
        text = text.replace(old, new, 1)

    abstract = (
        '密集纵向数据使潜在类别混合模型（LCMM）的随机效应处理、多指标似然与多初值搜索成为实际分析的计算瓶颈。'
        '我们提出 FastLCMM，将连续结果的随机效应解析边际化、低秩协方差聚合、自动微分与可审计多初值优化整合为 CPU/GPU 计算流程，保留所支持 LCMM 的边际似然目标。'
        '八项小样本连续模型对照与收敛的 R lcmm 参照达到分类完全一致及绝对 BIC 差小于 0.001；'
        '主程序集成后，五项 500 人、两类别完整搜索亦全部严格收敛并满足上述一致性标准。'
        '九份隐藏真实标签的四指标模拟在预设候选网格内均由 BIC 选中生成类别数，所选模型 ARI=1。'
        '在同一会话、同输入模型的两组双指标两类别对照中，FastLCMM GPU 相对单工作进程 R 的流程耗时比分别为 16.20 和 21.72。'
        '对 6,017 次 ICU 住院、237,249 行小时级记录的四指标负载，配对两类别 FastLCMM 完整拟合耗时 168.0 秒，'
        '而 R 在预设 30 分钟预算内未完成一类别初始化；另行冻结的两至五类别 FastLCMM 搜索均严格收敛，耗时 183.4–556.5 秒。'
        '同一 FastLCMM 实现的全量相同五起点 CPU/GPU 搜索显示 2.31 倍设备加速；小规模搜索未呈现普遍 GPU 优势。'
        '这些结果表明，FastLCMM 能在已验证的连续模型范围内保持数值一致性，并扩大密集纵向 LCMM 的实际可计算规模；加速幅度取决于模型、搜索协议与硬件。'
    )
    original_abstract = text.split('## 摘要\n\n', 1)[1].split('\n\n**关键词', 1)[0]
    replace_once(original_abstract, abstract)
    replace_once(
        '> 中文内审稿 v2（2026-10-05）。正文保留此前冻结的验证，并纳入主程序集成后的五项 N=500 完整 API 复跑和三组同一会话 R 对照。全量四指标 R 的预算对照正在执行；新增结果及源码分别绑定运行目录和 manifest。原 v1、早期未通过记录、源码快照及验证图表均保留。',
        '> 中文内审稿 v2（2026-10-06 更新）。纳入五项新版 N=500 完整 API 搜索、三组成功的同一会话 R 对照，以及全量四指标 R 的初始化超时与配对 FastLCMM K=2 结果。新增结果分别绑定运行目录、源码快照和 manifest；此前冻结结果、原 v1 及未通过记录均保留。')
    replace_once(
        '对双精度、多指标、全线性链接、随机截距且不超过 64 个可识别自由参数的模型，末端精修处理大队列的数值精度平台。',
        '末端精修用于处理总似然 score 接近阈值时的数值精度平台，限定于双精度、随机截距且不超过 64 个可识别自由参数的连续模型。已集成的路径包括单指标 linear、beta、I-spline，以及多指标全线性或 linear/I-spline 链接组合；不覆盖随机斜率、ordinal 或多指标 beta。多指标全线性路径保留原有有界精修，其余适用路径最多进行五轮可识别曲率检查，未通过时恢复精修前的候选状态。')
    replace_once('BIC 和 ARI 对照为归档 R 数值；同一会话的 R 用时另行补测。',
        'BIC 和 ARI 对照为归档 R 数值；其中两项 linear 模型另已完成同一会话 R 计时，见下文。')
    replace_once(
        '**对照进度。** 以下为已完成的 FastLCMM 全量结果。相同 6,017 次住院、237,249 行、四指标输入的 R lcmm K=2 对照已启动，包含 K=1 初始化，按预设总时间与内存预算记录初始化、搜索及终止状态；最终结果尚未完成。对照完成前，本节支持 FastLCMM 的全量计算可行性，不能给出相对 R 的全量加速倍数，也不能将旧小队列的 R 初始化失败当作全量失败。',
        '**同一会话的全量预算对照。** 相同 6,017 次住院、237,249 行、四指标输入下，R 的目标为 K=2，但在预设 1,800 秒总预算内未完成 K=1 初始化，监督器于 1,800.37 秒终止任务。R 任务进程树采样 RSS 峰值为 0.826 GiB，记录的停止原因为 timeout，未触发内存限制；没有完成的 R 模型、K=2 搜索或可用于数值比较的 BIC。配对 FastLCMM 使用 20 个 R-inspired 起点、maxiter=50、minit=100，含新 K=1、搜索、末端精修及逐起点持久化的模型流程耗时 167.99 秒，API conv=1，BIC=2,041,744.938；进程启动等监督范围总耗时为 173.37 秒，采样 RSS 峰值为 1.809 GiB，GPU allocated 峰值为 214.5 MiB。该结果表明在本机、此数据与所述协议的时间预算内，FastLCMM 完成拟合而 R 初始化未完成；不据此计算完整拟合加速倍数，也不推断 R 在更长预算或不同硬件下必然不能完成。调用前 R 设置与 RNG、所有日志和资源采样均保留；尚未返回的原生调用没有可恢复的中间迭代模型。结果见 `validation/reports/paper1_R_contemporaneous_20261005/summary.csv`。\n\n**此前冻结的全量类别数搜索。** 以下 K=2–5 结果来自原冻结协议（默认多样化起点、minit=80），与新增 R-inspired/minit=100 的 K=2 对照分别报告。')
    replace_once('**表3 | 全量四指标模型结果。**', '**表3 | 此前冻结的全量四指标模型结果。**')
    replace_once(
        '新增单指标、中规模双指标及小队列同一会话 R 计时已完成，其余 R 参照仍含历史归档；全量四指标 R 对照仍待完成，因此跨软件的全量加速幅度和资源边界不能由现有小规模比例推断。',
        '新增三组同一会话 R 对照均达到严格数值一致性；双指标流程耗时比为 16.20 和 21.72，单指标为 1.42。这些均是单次、R 单工作进程与 FastLCMM GPU 的软件流程比较，起点向量、优化器和实际计算量不同。全量 R 已在预设 30 分钟上限内未完成 K=1 初始化；该结果提供有界的计算可执行性证据，不能给出完整拟合的跨软件加速倍数，其余 R 参照仍有历史归档。')
    replace_once(
        '当前验证支持八项连续模型的严格 R 数值参照、6,017 次 ICU 住院四指标线性链接流程的 K=2–5 拟合，以及同参数 GPU 似然/梯度计算的优势。它证明所评估小时级协议的计算可行性。干净模拟重放和小队列相同初值搜索计时现已完成；更广密度、稳健性与跨硬件证据仍需按投稿主张补齐。FastLCMM 的贡献是扩大已实现 LCMM 的实际可计算规模，其适用范围限于已实现并验证的模型及所评估的计算协议。',
        'FastLCMM 通过重组精确边际似然计算和多初值优化，加速已实现的连续 LCMM。五项新版中规模完整 API 搜索及三组同一会话 R 对照均达到严格数值一致性。对 6,017 次 ICU 住院、237,249 行四指标负载，FastLCMM 配对 K=2 流程在 168.0 秒完成，R 在 30 分钟预算内仍未完成 K=1 初始化；此前冻结的 K=2–5 流程均可完成。同一实现的设备对照进一步支持 GPU 在全量任务中的收益。现有证据支持所评估小时级数据和协议的计算可行性；更广观测密度、困难数值情景及跨硬件表现仍需按相应主张验证。')
    replace_once(
        '| 小时双指标 R 对照 |',
        '| 新版完整 API 数值复核 | 500 模拟受试者 | 11,752 / 11,766 | 1 / 2 | 2 | 50 / 10；精修另记 | 五项当前 Fast；归档 R 数值 |\n'
        '| 同一会话 R 计时 | 500 / 50 | 11,752 / 11,766 / 1,872 | 1 / 2 | 2 | 50 / 50 / 5 起点；R 试搜10、最终100 | 两端含新 K1 与持久化；进程启动另记 |\n'
        '| 全量 R 预算与配对 Fast | 6,017 ICU stays | 237,249 | 4 | 目标2；R止于K1 | R：20/10/最终100；Fast：20/50；两端K1=100 | R 1,800秒上限；Fast 含新K1及持久化 |\n'
        '| 小时双指标 R 对照 |')
    replace_once(
        '- 本稿是冻结结果后的编辑修订；验证源码快照和旧稿保持原样，编辑版本另存哈希。',
        '- 新版完整 API 表：`../tables/validation_20261005/table8_integrated_API.csv`；同一会话 R 表：`../tables/validation_20261005/table9_contemporaneous_R.csv`。\n'
        '- 新增执行的完整协议、启动源码快照、逐调用状态及交付核查：`../../validation/reports/paper1_R_contemporaneous_20261005`；历史源码快照与旧稿保持原样，更新稿另存哈希。')
    MANUSCRIPT.write_text(text, encoding='utf-8')
    ABSTRACT.write_text('# 第一篇摘要：中文内审v2（2026-10-06 更新）\n\n' + abstract + '\n', encoding='utf-8')

    table_dir = ROOT / 'paper/tables/validation_20261005'
    replay = json.loads((FAST / 'api_replay/completed.json').read_text())
    rows = []
    for row in replay['results']:
        metrics = row['metrics']
        markers = 2 if row['case'].startswith('mult_') else 1
        rows.append(dict(model=row['case'],N=500,L=11766 if markers==2 else 11752,M=markers,K=2,
            rep=50,maxiter=10,**metrics,R_reference_provenance='archived_numerical_reference',
            timing_scope='Fast model workflow including checkpoints; archived R timing is not contemporaneous'))
    pd.DataFrame(rows).to_csv(table_dir / 'table8_integrated_API.csv', index=False, encoding='utf-8-sig')
    pd.DataFrame(summary['results']).to_csv(table_dir / 'table9_contemporaneous_R.csv', index=False, encoding='utf-8-sig')

    review_text = REVIEW.read_text(encoding='utf-8')
    marker = '## 2026-10-06：授权执行后的证据复核'
    assert marker not in review_text, 'Do not append the same review twice'
    review_text += '\n\n' + marker + '\n\n' + (
        '本节更新此前仅依据归档作出的判断；上文为历史内审记录。执行经作者授权，结果与日志不覆盖原记录，亦不构成期刊外审意见。\n\n'
        '| 原缺口 | 新证据 | 当前判断 |\n|---|---|---|\n'
        '| 当前版本与中规模 R 参照未闭环（M06） | 先前八项补跑保留；主程序集成后五项完整 API 均 conv=1、ARI_R=1、绝对 BIC 差小于0.001；27项测试通过 | 所测连续路径已补齐；不声称未重跑模型也全部重验 |\n'
        '| 缺少同一会话的软件计时 | 三组 R 单工作进程对照均严格数值一致，流程耗时比1.42、16.20、21.72 | 同输入模型下已补证据；单次计时，优化与随机向量仍不同 |\n'
        '| 全量 R 可执行性只有小队列历史失败 | 全量N=6017、L=237249、M=4，R在1800秒预算内未完成K1；当前Fast K2用时167.99秒、conv=1 | 已获得全量预算对照；没有R最终解，不计算完整拟合加速倍数，不称内存崩溃 |\n'
        '| 新版修正可能只在外部核查有效 | 三项非线性路径的严格收敛通过正常API自动完成；另有四个保存终点复核 | 主程序集成在已测范围通过 |\n\n'
        '**当前判断：第一篇的核心计算论证已显著加强，可以按有界的统计软件/计算实现论文继续准备投稿；尚不能判定已无审稿风险。** '
        '已解决的新版数值与同一会话R对照问题不再列为待做。若坚持强计算方法主张，剩余优先项是相同协议的规模/密度阶梯与组件作用证据；'
        '困难类别模拟只在声称普适恢复或统计推断时成为相应证据要求。原生分钟级实验尚未完成，现稿只将其作为应用需求。'
        '公开固定版本、轻量独立复现、实际数据库版本及作者/伦理事实仍需在正式投稿前闭环。全量CPU/GPU现有一对完整搜索，稳定倍数仍需重复；不为这些问题重新启动全量R网格。\n\n'
        '本次日志、资源、输入哈希、调用前RNG与已完成原生状态均保留。五项API保存258对初始/结束状态及10份完整API结果；'
        '全量R被停止的原生初始化仅有调用前状态，不能恢复调用中的未保存迭代。'
        '最终核查为 `../../validation/reports/paper1_R_contemporaneous_20261005/delivery_QA.json`，汇总表为同目录 `summary.csv`。\n')
    REVIEW.write_text(review_text, encoding='utf-8')

    integration_path = ROOT / 'validation/reports/stationarity_integration_20261005/integration_status.json'
    integration = json.loads(integration_path.read_text())
    integration.update(pending_checks=[],contemporaneous_R_attempts_finished=4,
        contemporaneous_R_pair_passes=3,full_R_stop_reason='timeout_during_K1_initialization',
        current_full_Fast_K2_conv=1,current_full_Fast_K2_seconds=full['elapsed_sec'],
        final_delivery_QA='validation/reports/paper1_R_contemporaneous_20261005/delivery_QA.json')
    integration_path.write_text(json.dumps(integration, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    proposed_path = integration_path.parent / 'proposed_R_tasks.json'
    proposed = json.loads(proposed_path.read_text())
    proposed.update(selected_execution_finished=True,current_completed_R_references=3,
        current_full_R_attempt='timeout during K1 initialization after 1800.37 seconds',
        full_current_Fast_control_completed=True)
    proposed_path.write_text(json.dumps(proposed, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')

    output_paths = [MANUSCRIPT, ABSTRACT, REVIEW, table_dir/'table8_integrated_API.csv', table_dir/'table9_contemporaneous_R.csv']
    manifest = dict(updated=datetime.now().isoformat(),no_new_markdown_files=True,
        before_archive=str(backup),model_reruns_in_this_finalizer=False,
        files={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in output_paths},
        evidence_QA_sha256=hashlib.sha256((RR/'delivery_QA.json').read_bytes()).hexdigest())
    (RR/'manuscript_delivery_manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    print(json.dumps(dict(updated=[str(p.relative_to(ROOT)) for p in output_paths],
        full_Fast_sec=full['elapsed_sec'],delivery_pass=qa['delivery_pass']),ensure_ascii=False,indent=2))


if __name__ == '__main__':
    main()
