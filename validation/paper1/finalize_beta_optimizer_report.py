"""Freeze source provenance and summarize all beta experiments, including failures."""
import argparse
import datetime
import difflib
import hashlib
import json
from pathlib import Path
import re
import shutil

ROOT = Path(__file__).resolve().parents[2]


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf-8')


def compact_result(path):
    row = read(path)
    return {key: row.get(key) for key in ['N', 'L', 'M', 'K', 'device', 'dtype', 'loglik', 'BIC',
            'conv', 'elapsed_this_K_sec', 'elapsed_from_begin', 'elapsed_sec', 'gpu_peak_allocated_bytes',
            'warnings', 'independently_evaluated_score', 'score', 'diagnostics']} | {'artifact': str(path.resolve())}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', required=True)
    args = parser.parse_args()
    root = Path(args.root).resolve()
    tests = root/'jobs/release_scope_pytest'
    test_status = read(tests/'status.json')
    assert test_status['state'] == 'completed' and test_status['exit_code'] == 0
    output = (tests/'stdout.log').read_text(encoding='utf-8-sig')
    passed = int(re.findall(r'(\d+) passed', output)[-1])
    engine = {p.relative_to(ROOT).as_posix(): digest(p) for p in sorted((ROOT/'src/fast_lcmm').glob('*.py'))}
    for name in ['final_default_cpu', 'final_default_gpu']:
        assert read(root/name/'CONTEXT.json')['source_sha256'] == engine
        assert read(root/'jobs'/name/'status.json')['state'] == 'completed'
    assert read(root/'final_state_verification/CONTEXT.json')['engine_sha256'] == engine
    files = [*sorted((ROOT/'src/fast_lcmm').glob('*.py')), *sorted((ROOT/'tests').glob('*.py'))]
    files += [ROOT/'docs/zh/02_api_reference.md', ROOT/'docs/en/02_api_reference.md',
              ROOT/'paper/scripts/replication_job_logger.py']
    for name in ['audit_optimizer_run.py', 'diagnose_beta_curvature.py', 'refine_saved_beta.py',
                 'run_beta_initialization_validation.py', 'verify_beta_final_results.py',
                 'finalize_beta_optimizer_report.py']:
        files.append(ROOT/'validation/paper1'/name)
    snapshot = root/'FINAL_SOURCE_SNAPSHOT'; snapshot.mkdir(exist_ok=False)
    manifest = {}
    for path in files:
        relative = path.relative_to(ROOT)
        target = snapshot/relative; target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)
        assert digest(path) == digest(target)
        manifest[relative.as_posix()] = {'sha256': digest(path), 'bytes': path.stat().st_size}
    write(root/'FINAL_SOURCE_MANIFEST.json', manifest)
    context = read(root/'CONTEXT.json')
    incremental = {}
    for relative, before_hash in context['before_sha256'].items():
        before, after = root/'before'/relative, ROOT/relative
        if before.exists():
            assert digest(before) == before_hash
            delta = list(difflib.unified_diff(before.read_text(encoding='utf-8-sig').splitlines(),
                         after.read_text(encoding='utf-8-sig').splitlines()))
            incremental[relative] = {'before_sha256': before_hash, 'after_sha256': digest(after),
                'lines_added': sum(x.startswith('+') and not x.startswith('+++') for x in delta),
                'lines_removed': sum(x.startswith('-') and not x.startswith('---') for x in delta)}
    jobs = []
    extra_root = ROOT/'validation/reports/beta_precondition_20261008_183615'
    for base in [root, extra_root]:
        for path in sorted((base/'jobs').glob('*/status.json')):
            job = read(path)
            assert job['state'] in {'completed', 'failed'}
            jobs.append({k: job.get(k) for k in ['job', 'state', 'elapsed_sec', 'peak_rss_bytes',
                'exit_code', 'stop_reason', 'r_enabled']} | {'status_path': str(path)})
    assert all(not j['r_enabled'] for j in jobs)
    unchanged = {}
    for relative, expected in {
        'paper/manuscript/manuscript_zh_v2_reviewed_20261005.md': 'c0d8bb2c90a9c6139f00c88ed65e1f80beb2853d34d71de68bed226f69acf6b1',
        'paper/manuscript/FastLCMM_中文论文_JSS_正式排版_20261006.docx': 'f1f59b67aac038c031112a823e3909cfd25154babe4ead80681d5b27e87e6881',
    }.items():
        actual = digest(ROOT/relative)
        assert actual == expected, relative
        unchanged[relative] = actual
    restored = read(root/'final_state_verification/RESTORED_RESULTS.json')
    prior = restored[-1]
    cpu = compact_result(root/'final_default_cpu/K2_RESULT.json')
    gpu = compact_result(root/'final_default_gpu/K2_RESULT.json')
    single = compact_result(root/'final_state_verification/SINGLE_BETA_RESULT.json')
    negative = compact_result(root/'final_independent_cpu/K2_RESULT.json')
    refinement = read(root/'refine_prior/RESULT.json')
    report = {
        'timestamp': datetime.datetime.now().astimezone().isoformat(),
        'scope_status': '本轮通用beta优化及失败保护已实现并验证；整体投稿验证仍未完成',
        'authoritative_repository': str(ROOT), 'version_status': 'development; no release or publication',
        'R_execution': False, 'R_parameters_used_for_optimization': False,
        'truth_used_for_optimization': False, 'manuscript_edited': False,
        'conclusions': [
            '中位数链接坐标与曲率预条件用于等价末端优化；保留原参数总score阈值、信息检查和失败状态。',
            '正尺度有限差分不再跨零；完整向量提议整组拒绝采样，耗尽时记录回退，不加入beta似然下限。',
            '独立双指标N=60、L=300、K=2在最终默认代码的CPU/GPU上均严格收敛；单指标控制亦严格收敛。',
            '原论文N=50、L=1177、双指标K=2仍未收敛。病态曲率和极小尺度是观察事实，尚未证明不存在有限MLE。',
            '中位数坐标起点扰动出现负面结果，已撤回默认，保留为显式实验选项；不筛掉失败实验。',
        ],
        'implementation': {
            'final_beta_refinement': {'identified_coordinate_limit': 64, 'lbfgs_rounds': 2,
                'lbfgs_maxiter_per_round': 50, 'newton_maxiter': 12, 'backtracking_trials_per_step': 16,
                'canonical_total_score_threshold': 1e-4, 'curvature_work_proxy_limit': 20_000_000,
                'likelihood_changed': False, 'additional_to_start_maxiter': True},
            'initialization': {'auto_one_class_fit_added': False, 'default_jitter': 'canonical',
                'experimental_option': "beta_start_jitter='median'", 'full_vector_max_draws': 32,
                'invalid_initializations_preserved': True, 'initialization_covariance_is_inference_SE': False},
            'durability': {'status_replace_permission_retries': 8, 'old_files_deleted': False,
                'checkpoint_replay_requires': ['same engine hash', 'same Torch', 'same driver/controls/device',
                    'unchanged input digest', 'exact starting model state and saved requires_grad flags'],
                'completed_stage_results_and_RNG_saved': True,
                'legacy_GPU_replay_reused_stages': 1,
                'limitation': '旧GPU阶段的后续浮点状态不完全一致时未复用，仍重新计算；并未宣称全部旧起点均被恢复。'},
        },
        'test_matrix': {'final_pytest_passed': passed, 'artifact': str(tests/'stdout.log'),
            'coverage': ['坐标似然等价', '链式梯度与有限差分', '冻结参数与识别约束', '极小正尺度与原状态恢复',
                '无效提议及32次采样耗尽', '初值失败隔离', '曲率工作量限制', '状态写入短暂/持续锁',
                '完整阶段复用、嵌套阶段顺序、输入变化拒绝复用', '既有模型与API回归']},
        'final_independent_cpu': cpu, 'final_independent_gpu': gpu,
        'device_comparison': read(root/'final_state_verification/DEVICE_COMPARISON.json'),
        'single_beta_control': single,
        'original_mixed_beta': {k: prior[k] for k in ['N', 'L', 'M', 'K', 'conv', 'loglik', 'BIC', 'score',
            'min_posterior_prop', 'beta_links']} | {
                'original_fit_artifact': str(root/'prior_minit_domain_fixed/K2_RESULT.json'),
                'final_source_restoration_verified': True,
                'fresh_fit_on_this_exact_final_manifest': False,
                'owned_state_refinement_before_loglik': refinement['original_loglik'],
                'owned_state_refinement_after_loglik': refinement['loglik'],
                'owned_state_refinement_converged': refinement['converged']},
        'negative_experiment': negative | {'mode': 'median jitter as trial default, since withdrawn',
            'conclusion': '本次只找到近乎空类的较差解；不作为通用性能或收敛改善证据。'},
        'comparison_limits': [
            '旧独立任务是3个随机起点/seed88409；本轮对照是显式单类初值+5起点/seed88691，不是同预算优化通过率对照。',
            'CPU/GPU最终对照均包含单类初始化；数据规模小，GPU更慢，不据此宣称加速。',
            '即使conv=1，也不证明全局最优、统计可识别性或正确类别数；近乎空类结果仍有警告。',
            '本轮未重新运行原30个分类案例、K=3–5矩阵、全量SICdb或R参照；原表不据此更新。',
        ],
        'diagnostic_artifacts': [str(extra_root/'curvature_prior.json'), str(root/'curvature_collapsed.json'),
            str(root/'refine_prior/RESULT.json'), str(root/'refine_collapsed/RESULT.json')],
        'failures_retained': {
            'prior_minit': '正尺度有限差分跨零，现已修复；失败日志原样保留。',
            'independent_minit_domain_fixed_gpu': 'Windows状态文件替换WinError5；原检查点保留，重试/续跑已验证。',
            'full_pytest': '两个新增测试替身的函数签名写错，已修正；最终全套通过。',
        },
        'resources': {'jobs': jobs, 'elapsed_sec_sum_including_failed_runs': round(sum(j['elapsed_sec'] for j in jobs), 3),
            'peak_process_tree_RSS_bytes': max(j['peak_rss_bytes'] for j in jobs),
            'limits': context['limits'], 'execution': 'sequential fits/tests',
            'progress': 'stdout/stderr, per-stage events/checkpoints, resource samples every 0.5s',
            'safe_cancel': 'supervisor stops only its child process tree; saved completed stages remain',
            'report_tree_bytes_before_report': sum(p.stat().st_size for p in root.rglob('*') if p.is_file()),
            'checkpoint_count': len(list(root.rglob('*.pt')))},
        'incremental_source_changes': incremental, 'final_engine_sha256': engine,
        'source_snapshot': str(snapshot), 'source_manifest': str(root/'FINAL_SOURCE_MANIFEST.json'),
        'unchanged_manuscript_sha256': unchanged,
        'old_submission_archive': {'path': str(ROOT/'paper/replication/FastLCMM_源码与复现材料_20261006.zip'),
            'rebuilt': False, 'contains_current_fixes': False},
        'remaining_work': ['原混合beta问题的边界路径/条件优化诊断，区分参数不可表示、弱可识别和优化不足。',
            '继续K=3–5与分类模型的独立搜索稳健性验证；不得改写旧23/30结论。',
            '全部证据稳定后，才更新论文数值和源码复现包。'],
    }
    target = root/'BETA_OPTIMIZER_REPORT.json'
    write(target, report)
    write(ROOT/'validation/reports/LATEST_BETA_PRECONDITION.json', {
        'root': str(root), 'status': 'validated_with_open_beta_boundary_issue', 'report': str(target)})
    print(json.dumps({'report': str(target), 'tests_passed': passed,
        'device_difference': report['device_comparison']['loglik_abs_difference'],
        'jobs': len(jobs), 'total_elapsed_sec': report['resources']['elapsed_sec_sum_including_failed_runs'],
        'peak_rss_GiB': report['resources']['peak_process_tree_RSS_bytes']/1024**3}, ensure_ascii=False))


if __name__ == '__main__': main()
