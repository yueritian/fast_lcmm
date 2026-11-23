"""Record the executed scope without rewriting earlier planning history."""
import json
from pathlib import Path
import pandas as pd
from run_logged_job import atomic_json,now

ROOT=Path(__file__).resolve().parents[2]
RUN=ROOT/'validation/reports/paper1_20261005_112644'

def append_revision(path,heading,body):
    text=path.read_text(encoding='utf-8')
    if heading in text: text=text[:text.index(heading)].rstrip()
    path.write_text(text+'\n\n'+heading+'\n\n'+body.strip()+'\n',encoding='utf-8')

def main():
    truth=json.loads((RUN/'truth_progress.json').read_text())
    pair=pd.read_csv(ROOT/'paper/tables/validation_20261005/table7_full_device_search.csv').iloc[0]
    qa=json.loads((ROOT/'paper/figures/validation_20261005/figure_qa.json').read_text())
    if len(truth)!=9 or not all(row['exit_code']==0 for row in truth):
        raise ValueError('Truth replay incomplete')
    if not all(row['visual_inspected'] and row['pdf_text_extractable'] for row in qa):
        raise ValueError('Figure QA incomplete')
    status={'state':'completed_evaluated_scope','finished':now(),'R_execution':False,
        'tests_passed':33,'strict_R_continuous_anchors':8,
        'full_hourly_K':[2,3,4,5],'simulation_candidates':30,
        'candidate_conv1':23,'BIC_recovery_conv1_ARI1_datasets':9,
        'frozen_n300_pairs':3,'full_pair_count':1,
        'full_pair_initial_tensors_identical':bool(pair['initial_parameters_max_abs_difference']==0),
        'full_pair_CPU_GPU_ratio':float(pair['cpu_over_gpu']),
        'known_remaining':['native-minute evidence','difficult simulation/inference coverage',
            'multivariate beta optimization','ordinal numerical replay',
            'device-dependent initialization RNG','final public release and administrative fields']}
    atomic_json(RUN/'final_validation_status.json',status)
    (RUN/'RUN_STATUS.txt').write_text('Evaluated first-paper scope completed.\n'+
        json.dumps(status,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    body=f'''用户已授权执行，此前“未运行”仅表示准备阶段。当前 33 项测试通过，八项连续 R 冻结参照严格通过。6,017 人/237,249 行小时聚合数据的四指标 K=2–5 全部严格收敛，用时 183.35、315.32、467.43、556.50 秒；总计 25.38 分钟。

九份模拟的 30 个候选均运行完成，23 个严格收敛、7 个不收敛；BIC 所选模型全部选中真 K、conv=1、ARI=1。没有按真值排除未选候选。n=300 三轮相同初值搜索 CPU 中位 18.18 秒、GPU 29.59 秒；全量一组五起点相同初值对照 CPU {pair['cpu_mixture_sec']:.2f} 秒、GPU {pair['gpu_mixture_sec']:.2f} 秒，比例 {pair['cpu_over_gpu']:.2f}，分区一致、BIC 绝对差 {abs(pair['delta_BIC_cpu_minus_gpu']):.3g}。固定参数全量核心比例 3.71，范围不能与完整搜索混淆。

R 本次未启动。低内存保护和先前失败记录全部保留；释放内存后恢复完成。正文/摘要、中英稿、7 张聚合表和4幅新版图已更新，PDF/SVG 文字及字体、TIFF 分辨率与 PNG 目视检查通过。旧 DOCX/PDF 稿件未同步；源码尚未公开发布/提交。存在部分设备相关初值 RNG 消耗，计时公平性由保存向量逐张量相同证明，不能只依赖 seed 或诊断标签。

已达到所评估小时级连续主流程的本机可用性与计算证据要求。它不代表 R 功能全集或投稿包已经全部完成；原生分钟级、困难模拟/推断覆盖、非线性多指标 beta、ordinal 重验、目标期刊与行政字段仍需按最终论文主张处理。

完整执行与追溯：[paper1_execution_20261005.md](C:/chenph/python/fast_lcmm/docs/reviews/paper1_execution_20261005.md)。投稿缺口：[submission_gaps_after_validation_20261005.md](C:/chenph/python/fast_lcmm/paper/manuscript/submission_gaps_after_validation_20261005.md)。'''
    for name in ('docs/reviews/fix_report_20261005.md','paper/manuscript/publication_plan_20261005.md'):
        append_revision(ROOT/name,'## 第一篇授权执行的最终状态（2026-10-05）',body)
    report=(RUN/'RUN_REPORT.md').read_text(encoding='utf-8')
    report+='''
## 直接打开交付物

- [新版摘要](C:/chenph/python/fast_lcmm/paper/manuscript/abstract_verified_20261005.md)
- [英文正文](C:/chenph/python/fast_lcmm/paper/manuscript/manuscript_en_v1.md)
- [中文正文](C:/chenph/python/fast_lcmm/paper/manuscript/manuscript_zh_v1.md)
- [算法推导](C:/chenph/python/fast_lcmm/paper/manuscript/computational_algorithm_20261005.md)
- [投稿缺口](C:/chenph/python/fast_lcmm/paper/manuscript/submission_gaps_after_validation_20261005.md)
- [设备对照图](C:/chenph/python/fast_lcmm/paper/figures/validation_20261005/figure5_device_comparison.pdf)
- [初值/终点对照表](C:/chenph/python/fast_lcmm/paper/tables/validation_20261005/table7_full_device_search.csv)
- [原始执行报告及日志目录](C:/chenph/python/fast_lcmm/validation/reports/paper1_20261005_112644/RUN_REPORT.md)

原运行失败和历史记录没有删除。最终源码快照与资源账目保留在原运行目录；不含患者级数据的源码快照仍是本地交付，并非已发布版本。
'''
    (ROOT/'docs/reviews/paper1_execution_20261005.md').write_text(report,encoding='utf-8')
    print(json.dumps(status,ensure_ascii=False))

if __name__=='__main__': main()
