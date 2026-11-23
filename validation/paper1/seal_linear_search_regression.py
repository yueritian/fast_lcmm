"""Seal completed fresh-fit evidence without fitting or changing model criteria."""
import argparse
from collections import Counter
import csv
import datetime
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import shutil
from run_logged_job import atomic_json

ROOT = Path(__file__).resolve().parents[2]


def read(path): return json.loads(Path(path).read_text(encoding='utf-8-sig'))
def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def require(condition, message):
    if not condition: raise ValueError(message)


def rows(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def ari(first, second):
    require(len(first) == len(second), 'Classification length mismatch')
    choose = lambda n: n * (n - 1) / 2
    n = choose(len(first))
    if not n: return 1.0
    a = sum(map(choose, Counter(first).values()))
    b = sum(map(choose, Counter(second).values()))
    matched = sum(map(choose, Counter(zip(first, second)).values()))
    expected = a * b / n
    denominator = (a + b) / 2 - expected
    return (matched - expected) / denominator if denominator else 1.0


def completed_job(path):
    job = read(path / 'status.json')
    require(job['state'] == 'completed' and job['exit_code'] == 0, f'Incomplete job: {path}')
    require(not job.get('r_enabled', False), f'R unexpectedly enabled: {path}')
    return job


def disk_stats(directory):
    files = [p for p in directory.rglob('*') if p.is_file()]
    return dict(files=len(files), bytes=sum(p.stat().st_size for p in files))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', required=True)
    parser.add_argument('--audit-root', required=True)
    args = parser.parse_args()
    out, audit = Path(args.out).resolve(), Path(args.audit_root).resolve()
    plan, status, progress = read(out/'PLAN.json'), read(out/'STATUS.json'), read(out/'PROGRESS.json')
    require(status['state'] == 'completed', 'Cannot seal unfinished regression')
    indices = [p['index'] for p in plan['candidates']]
    require(len(indices) == len(set(indices)) and indices == [p['index'] for p in progress],
        'Planned candidates must be completed exactly once and in order')
    manifest = read(out/'SOURCE_MANIFEST.json')
    engine = {p.relative_to(ROOT).as_posix(): sha(p) for p in sorted((ROOT/'src/fast_lcmm').glob('*.py'))}
    require(engine == manifest['engine_sha256'], 'Frozen engine changed')
    for section in ('engine_sha256', 'helper_sha256', 'manuscript_sha256'):
        for name, digest in manifest[section].items():
            require(sha(ROOT/name) == digest, f'Frozen file changed: {name}')
            if section != 'manuscript_sha256':
                require(sha(out/'SOURCE_SNAPSHOT'/name) == digest, f'Invalid snapshot: {name}')
    baseline = Path(plan['baseline'])
    previous = {r['index']: r for r in read(baseline/'PROGRESS.json')}
    expected_cases = {f"candidate_{p['index']:02d}_K{p['K']}" for p in plan['candidates']}
    require({p.name for p in (out/'candidates').iterdir() if p.is_dir()} == expected_cases,
        'Unexpected or missing candidate directory')
    table, cases = [], []
    for item, comparison in zip(plan['candidates'], progress):
        name = f"candidate_{item['index']:02d}_K{item['K']}"
        case, oldcase = out/'candidates'/name, baseline/'candidates'/name
        require(read(case/'COMPARISON.json') == comparison, f'Comparison mismatch: {name}')
        verified, curvature, prior = read(case/'VERIFIED.json'), read(case/'CURVATURE_VERIFIED.json'), previous[item['index']]
        context, before = read(case/'CONTEXT.json'), prior['verification']
        require(all(verified[k] == before[k] for k in ('N','L','M','K')) and verified['K'] == item['K']
            and all(curvature[k] == verified[k] for k in ('N','L','K')), f'Saved dimensions mismatch: {name}')
        require(sha(item['input']) == item['input_sha256'], f'Input changed: {name}')
        model = case/f"K{item['K']}_fitted_result.pt"
        require(sha(model) == verified['result_sha256'] == curvature['source_sha256'], f'Saved model mismatch: {name}')
        require(sha(oldcase/model.name) == before['result_sha256'], f'Baseline model changed: {name}')
        require(context['engine_sha256'] == engine and context['input_sha256'] == item['input_sha256']
            and context['controls'] == dict(K=item['K'],seed=item['seed'],rep=10,maxiter=20,
                minit_maxiter=30,start_strategies='random_minit',device='cuda',dtype='float64',gh_nodes=10)
            and not context['truth_used_for_optimization']
            and not context['R_used'], f'Invalid fitting context: {name}')
        require(curvature['engine_sha256'] == {Path(p).name: d for p, d in engine.items()}
            and curvature['input_sha256'] == item['input_sha256'] and not curvature['optimization_performed']
            and not curvature['truth_columns_loaded'] and not curvature['R_used'], f'Invalid independent audit: {name}')
        ll_difference = abs(curvature['score']['evaluated_loglik'] - verified['loglik'])
        score_difference = abs(curvature['score']['max_abs_score'] - verified['score']['max_abs_score'])
        require(ll_difference <= 1e-8 and score_difference <= 1e-7, f'CPU/CUDA audit inconsistency: {name}')
        threshold = max(1e-10, max(curvature['raw_eigenvalues']) * 1e-12)
        positive = min(curvature['raw_eigenvalues']) > threshold
        require(math.isclose(threshold, curvature['information_threshold'], rel_tol=1e-12)
            and positive == curvature['positive_information'], f'Information criterion mismatch: {name}')
        certified = verified['diagnostics'].get('precision_certified', False)
        require(not certified or (positive and curvature['score']['score_satisfied']), f'False certificate: {name}')
        require(verified['conv'] != 1 or verified['score']['score_satisfied'], f'False public convergence: {name}')
        current_classes, old_classes = rows(case/f"K{item['K']}_classes.csv"), rows(oldcase/f"K{item['K']}_classes.csv")
        current_by_id, old_by_id = {r['ID']: r for r in current_classes}, {r['ID']: r for r in old_classes}
        require(len(current_by_id) == len(current_classes) == verified['N'] and
            len(old_by_id) == len(old_classes) == verified['N'] and current_by_id.keys() == old_by_id.keys(),
            f'Subject alignment mismatch: {name}')
        require(all(r['generated_class'] == old_by_id[i]['generated_class'] for i, r in current_by_id.items()),
            f'Truth assessment labels changed: {name}')
        labels = [r['fast_class'] for r in current_by_id.values()]
        hard_counts = [labels.count(str(k)) for k in range(1,item['K']+1)]
        require(hard_counts == verified['diagnostics']['hard_class_counts'] and sum(hard_counts) == verified['N'],
            f'Saved hard class counts mismatch: {name}')
        truth_ari = ari(labels, [r['generated_class'] for r in current_by_id.values()])
        summary = rows(case/'truth_recovery_summary.csv')[0]
        require(abs(truth_ari-float(summary['truth_ari'])) < 1e-12, f'Truth ARI mismatch: {name}')
        job, audit_job = completed_job(out/'jobs'/name), completed_job(out/'jobs'/(name+'_curvature'))
        old_audit_path = audit/f"audit_{item['index']:02d}.json"
        old_audit = read(old_audit_path) if old_audit_path.exists() else None
        if old_audit:
            require(old_audit['source_sha256'] == before['result_sha256']
                and abs(old_audit['score']['evaluated_loglik']-before['loglik']) <= 1e-8
                and abs(old_audit['score']['max_abs_score']-before['score']['max_abs_score']) <= 1e-7,
                'Prior audit model/likelihood/score mismatch')
        row = dict(index=item['index'], dataset=item['dataset'], N=verified['N'], L=verified['L'], M=verified['M'], K=item['K'],
            old_conv=before['conv'], new_conv=verified['conv'], old_BIC=before['BIC'], new_BIC=verified['BIC'],
            delta_BIC=verified['BIC']-before['BIC'], old_loglik=before['loglik'], new_loglik=verified['loglik'],
            old_full_score=before['score']['max_abs_score'], new_full_score=verified['score']['max_abs_score'],
            old_truth_ARI=prior['current']['truth_ari'], new_truth_ARI=truth_ari,
            old_new_classification_ARI=ari(labels, [old_by_id[i]['fast_class'] for i in current_by_id]),
            min_information_eigenvalue=min(curvature['raw_eigenvalues']), information_threshold=threshold,
            positive_information=positive, precision_certified=certified,
            independently_reproduced_precision=verified['conv']==1 and curvature['score']['score_satisfied'] and positive,
            old_precision_certified=before['diagnostics'].get('precision_certified',False),
            numerical_guard_active=verified['score']['numerical_guard_active'],
            old_numerical_guard_active=before['score']['numerical_guard_active'],
            old_min_information_eigenvalue=min(old_audit['raw_eigenvalues']) if old_audit else None,
            old_information_threshold=old_audit['information_threshold'] if old_audit else None,
            old_positive_information=old_audit['positive_information'] if old_audit else None,
            posterior_class_proportions=curvature['posterior_class_proportions'],
            old_posterior_class_proportions=old_audit['posterior_class_proportions'] if old_audit else None,
            old_hard_class_counts=before['diagnostics']['hard_class_counts'],
            hard_class_counts=hard_counts,
            old_fit_sec=prior['current']['elapsed_sec'], new_fit_sec=float(summary['elapsed_sec']),
            fit_logged_sec=job['elapsed_sec'], audit_logged_sec=audit_job['elapsed_sec'],
            peak_process_tree_RSS_bytes=max(job['peak_rss_bytes'],audit_job['peak_rss_bytes']))
        table.append(row)
        cases.append(dict(**row, cpu_cuda_LL_difference=ll_difference, cpu_cuda_score_difference=score_difference,
            old_information_audit=str(old_audit_path) if old_audit else None,
            original_model=str(oldcase/model.name), saved_model_sha256=verified['result_sha256'],
            artifacts=[str(p.resolve()) for p in sorted(case.iterdir()) if p.is_file()],
            disk_stats={kind:disk_stats(directory) for kind,directory in [('fit_logs',out/'jobs'/name),
                ('audit_logs',out/'jobs'/(name+'_curvature')),('checkpoints',out/'checkpoints'/name),('saved_artifacts',case)]},
            fit_logs=str(out/'jobs'/name), audit_logs=str(out/'jobs'/(name+'_curvature')),
            checkpoints=str(out/'checkpoints'/name), old_artifacts=str(oldcase)))
    reviews = {}
    for filename in ('SPEC_REVIEW.json','STANDARDS_REVIEW.json'):
        evidence = read(audit/filename)
        digests = evidence.get('reviewed_sha256', {})
        if filename == 'SPEC_REVIEW.json':
            digests = {p: evidence[k] for p,k in [('src/fast_lcmm/_stationarity.py','reviewed_stationarity_sha256'),
                ('src/fast_lcmm/_multlcmm.py','reviewed_multlcmm_sha256'),('tests/test_stationarity_polish.py','reviewed_stationarity_tests_sha256')]}
        require(all(sha(ROOT/p) == d for p,d in digests.items()), f'Review no longer covers current files: {filename}')
        reviews[filename] = dict(path=str(audit/filename), sha256=sha(audit/filename), reviewed_sha256=digests, review=evidence)
    tests = {}
    for name in ('final_full_tests', 'final_targeted'):
        path = audit/'jobs'/name; job = completed_job(path)
        output = (path/'stdout.log').read_text(encoding='utf-8', errors='replace')
        tests[name] = dict(status=job, stdout_sha256=sha(path/'stdout.log'),
            summary=re.findall(r'\d+ passed(?:, \d+ warnings)? in [^\r\n]+', output)[-1:])
        require(bool(tests[name]['summary']), f'Missing pytest summary: {name}')
    prototypes = [dict(path=str(p), sha256=sha(p), fresh_fit=False, precision_certified=False,
        final_score=read(p)['final_score'], last_trace_point=read(p)['trace'][-1],
        caveat='Endpoint-only exploratory search; not an independently certified fresh fit. prototype_26 reaches the prior floor and is rejected.')
        for p in sorted(audit.glob('prototype_*/TRACE.json'))]
    buffer = io.StringIO(newline=''); writer = csv.DictWriter(buffer, fieldnames=list(table[0])); writer.writeheader(); writer.writerows(table)
    temporary = out/'COMPARISON_TABLE.csv.tmp'
    with temporary.open('w',encoding='utf-8-sig',newline='') as stream:
        stream.write(buffer.getvalue()); stream.flush(); os.fsync(stream.fileno())
    os.replace(temporary,out/'COMPARISON_TABLE.csv')
    snapshot = out/'SOURCE_SNAPSHOT'/'validation/paper1'/Path(__file__).name
    shutil.copy2(__file__,snapshot)
    atomic_json(out/'OPTIMIZATION_REPORT.json',dict(sealed=datetime.datetime.now().astimezone().isoformat(),
        source_manifest=manifest,sealing_helper=dict(path=str(Path(__file__).resolve()),sha256=sha(__file__),snapshot=str(snapshot)),
        planned_indices=indices,fresh_fits=len(cases),public_conv1_count=sum(r['new_conv']==1 for r in table),
        precision_certified_count=sum(r['precision_certified'] for r in table),cases=cases,reviews=reviews,final_tests=tests,
        independently_reproduced_precision_count=sum(r['independently_reproduced_precision'] for r in table),
        initial_targeted_fixture_failure=dict(path=str(audit/'jobs/targeted_after_review'),
            status=read(audit/'jobs/targeted_after_review/status.json'),
            correction='Test-only boundary fixture: K=20 produced 64 free coordinates and did not exceed the limit; K=21 produces 67. Corrected fixture crosses the unchanged >64 guard. Final full suite passes.'),
        endpoint_prototypes=prototypes,comparison_table_sha256=sha(out/'COMPARISON_TABLE.csv'),
        total_fit_sec=sum(r['new_fit_sec'] for r in table),total_logged_sec=sum(r['fit_logged_sec']+r['audit_logged_sec'] for r in table),
        peak_process_tree_RSS_bytes=max(r['peak_process_tree_RSS_bytes'] for r in table),R_used=False,manuscripts_unchanged=True,
        limitations=['Only the selected planned candidates were freshly fitted on final source. The prior 27/30 matrix uses prior source; no full new 30/30 or unchanged entire-grid selection claim.',
            'Public conv=1 and precision_certified are distinct. Neither certifies a global optimum.',
            'Additional precision work prevents interpretation as an equal-compute speed benchmark.',
            'Truth labels are used only for post-fit assessment, never optimization. No R was launched.',
            'Prototype search results are separate diagnostic evidence, not fresh-fit successes.',
            'Independent CPU/CUDA consistency tolerances: LL absolute 1e-8; full-score absolute 1e-7. Original score and information certification criteria remain unchanged.']))
    print(json.dumps(dict(sealed=str(out),fresh_fits=len(cases),public_conv1=sum(r['new_conv']==1 for r in table))),flush=True)


if __name__ == '__main__': main()
