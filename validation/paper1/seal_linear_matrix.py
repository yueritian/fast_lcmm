"""Aggregate two sealed, disjoint fresh-fit rounds into the original full grid."""
import argparse
from collections import defaultdict
import csv
import datetime
import io
import json
import math
import os
from pathlib import Path
import re
import shutil
from run_logged_job import atomic_json
from seal_linear_search_regression import ROOT, read, sha, require, rows, completed_job, disk_stats


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--round', action='append', required=True, dest='rounds')
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    rounds, out = [Path(p).resolve() for p in args.rounds], Path(args.out).resolve()
    require(len(rounds) == 2 and len(set(rounds)) == 2, 'Two distinct sealed rounds are required')
    require(not out.exists(), 'Aggregate output must be a new directory')
    reports = [read(p/'OPTIMIZATION_REPORT.json') for p in rounds]
    manifests = [read(p/'SOURCE_MANIFEST.json') for p in rounds]
    require(all(m == r['source_manifest'] for m,r in zip(manifests,reports)), 'Sealed source manifest mismatch')
    engine = {p.relative_to(ROOT).as_posix():sha(p) for p in sorted((ROOT/'src/fast_lcmm').glob('*.py'))}
    require(manifests[0]['engine_sha256'] == manifests[1]['engine_sha256'] == engine, 'Engine freeze mismatch')
    for section in ('helper_sha256','manuscript_sha256'):
        require(manifests[0][section] == manifests[1][section], f'Round freeze mismatch: {section}')
        require(all(sha(ROOT/p) == d for p,d in manifests[0][section].items()), f'Current files changed: {section}')
    baselines = [Path(read(p/'PLAN.json')['baseline']).resolve() for p in rounds]
    require(baselines[0] == baselines[1], 'Round baselines differ')
    baseline = baselines[0]
    original = read(baseline/'PLAN.json')['candidates']
    old = {p['index']:p for p in read(baseline/'PROGRESS.json')}
    require([p['index'] for p in original] == list(range(1,31)), 'Original thirty-candidate plan is required')
    expected = {p['index']:p for p in original}
    candidates, evidence = {}, []
    signature = ('index','dataset','K','seed','input_sha256')
    for directory, report, manifest in zip(rounds,reports,manifests):
        state, plan = read(directory/'STATUS.json'), read(directory/'PLAN.json')
        require(state['state'] == 'completed' and not plan['R_used'] and plan['saved_endpoints_not_used_as_initialization'],
            f'Round incomplete or invalid protocol: {directory}')
        require(report['fresh_fits'] == len(plan['candidates']) == len(report['cases']), 'Sealed candidate count mismatch')
        require(report['planned_indices'] == [p['index'] for p in plan['candidates']], 'Sealed plan ordering mismatch')
        require(sha(directory/'COMPARISON_TABLE.csv') == report['comparison_table_sha256'], 'Sealed CSV changed')
        require(sha(report['sealing_helper']['path']) == sha(report['sealing_helper']['snapshot'])
            == report['sealing_helper']['sha256'], 'Sealing helper digest changed')
        for section in ('engine_sha256','helper_sha256'):
            require(all(sha(directory/'SOURCE_SNAPSHOT'/p) == d for p,d in manifest[section].items()), 'Frozen snapshot changed')
        csv_rows = rows(directory/'COMPARISON_TABLE.csv')
        require(len(csv_rows) == len(report['cases']), 'CSV row count mismatch')
        for item, case, csv_row in zip(plan['candidates'],report['cases'],csv_rows):
            index = item['index']
            require(index in expected and index not in candidates, 'Duplicated or unexpected original candidate')
            require(all(item[k] == expected[index][k] for k in signature), 'Original candidate signature mismatch')
            require(case['index'] == index and all(csv_row[k] == ('' if case[k] is None else str(case[k])) for k in csv_row),
                'Sealed report/CSV content mismatch')
            name = f"candidate_{index:02d}_K{item['K']}"
            path = directory/'candidates'/name
            verified, curvature, context = read(path/'VERIFIED.json'), read(path/'CURVATURE_VERIFIED.json'), read(path/'CONTEXT.json')
            prior = old[index]['verification']
            require(all(case[k] == verified[k] == prior[k] for k in ('N','L','M','K')), 'Original data dimensions changed')
            require(sha(item['input']) == item['input_sha256'] == context['input_sha256'], 'Original input changed')
            require(sha(path/f"K{item['K']}_fitted_result.pt") == verified['result_sha256']
                == curvature['source_sha256'] == case['saved_model_sha256'], 'Saved model digest mismatch')
            require(sha(case['original_model']) == prior['result_sha256'], 'Baseline model changed')
            require(context['engine_sha256'] == engine and context['driver_sha256'] == manifest['helper_sha256'][
                'validation/benchmarks/simulation_truth_recovery/scripts/fit_truth_recovery.py']
                and context['wrapper_sha256'] == manifest['helper_sha256']['validation/paper1/run_truth_candidate.py'],
                'Fitting source mismatch')
            require(context['controls'] == dict(K=item['K'],seed=item['seed'],rep=10,maxiter=20,minit_maxiter=30,
                start_strategies='random_minit',device='cuda',dtype='float64',gh_nodes=10), 'Original fitting controls changed')
            require(not context['R_used'] and not context['truth_used_for_optimization'] and not report['R_used']
                and report['manuscripts_unchanged'], 'R/truth/manuscript invariant failed')
            require(curvature['engine_sha256'] == {Path(p).name:d for p,d in engine.items()}
                and curvature['input_sha256'] == item['input_sha256'] and not curvature['optimization_performed']
                and not curvature['truth_columns_loaded'] and not curvature['R_used'], 'Independent audit source mismatch')
            require(abs(curvature['score']['evaluated_loglik']-verified['loglik']) <= 1e-8
                and abs(curvature['score']['max_abs_score']-verified['score']['max_abs_score']) <= 1e-7,
                'Saved-point CPU/CUDA score or likelihood inconsistent')
            threshold = max(1e-10,max(curvature['raw_eigenvalues'])*1e-12)
            positive = min(curvature['raw_eigenvalues']) > threshold
            reproduced = verified['conv'] == 1 and curvature['score']['score_satisfied'] and positive
            require(math.isclose(curvature['information_threshold'],threshold,rel_tol=1e-12)
                and curvature['positive_information'] == case['positive_information'] == positive
                and case['independently_reproduced_precision'] == reproduced, 'Original information criterion mismatch')
            require(case['precision_certified'] == verified['diagnostics'].get('precision_certified',False)
                and (not case['precision_certified'] or reproduced), 'Self-reported precision not reproduced')
            require(case['new_conv'] == verified['conv'] and case['new_BIC'] == verified['BIC']
                and case['new_loglik'] == verified['loglik'] and case['new_full_score'] == verified['score']['max_abs_score']
                and (verified['conv'] != 1 or verified['score']['score_satisfied']), 'Saved new metrics mismatch')
            require(case['old_conv'] == prior['conv'] and case['old_BIC'] == prior['BIC']
                and case['old_loglik'] == prior['loglik'] and case['old_full_score'] == prior['score']['max_abs_score'],
                'Baseline comparison metrics mismatch')
            for suffix in ('','_curvature'): completed_job(directory/'jobs'/(name+suffix))
            candidates[index] = dict(**case, seed=item['seed'],input_sha256=item['input_sha256'],round=str(directory))
        for review in report['reviews'].values():
            require(sha(review['path']) == review['sha256']
                and all(sha(ROOT/p) == d for p,d in review['reviewed_sha256'].items()), 'Reviewed source digest mismatch')
        for test in report['final_tests'].values():
            job = test['status']
            require(job['state'] == 'completed' and job['exit_code'] == 0 and not job['r_enabled']
                and sha(job['stdout']) == test['stdout_sha256'], 'Final test evidence changed')
        evidence.append(dict(round=str(directory),report_sha256=sha(directory/'OPTIMIZATION_REPORT.json'),
            csv_sha256=sha(directory/'COMPARISON_TABLE.csv'),manifest_sha256=sha(directory/'SOURCE_MANIFEST.json'),
            disk_stats=disk_stats(directory)))
    require(set(candidates) == set(expected), 'Original grid omissions')
    require(reports[0]['reviews'] == reports[1]['reviews'] and reports[0]['final_tests'] == reports[1]['final_tests'],
        'Final source reviews/tests differ between rounds')
    full_test = reports[0]['final_tests']['final_full_tests']
    require(any(re.search(r'\b248 passed\b',line) for line in full_test['summary']), 'Expected 248-test final evidence missing')
    complete = [candidates[i] for i in range(1,31)]
    groups = defaultdict(list)
    for row in complete: groups[row['dataset']].append(row)
    require(len(groups) == 9, 'Original nine datasets required')
    selections = {}
    generation_metadata = {}
    for dataset, grid in groups.items():
        generation = ROOT/'validation/reports/paper1_20261005_112644/truth'/dataset/'input_manifest.json'
        metadata = read(generation)
        require(metadata['sha256'] == grid[0]['input_sha256'] and metadata['seed'] == grid[0]['seed']
            and sorted(metadata['candidate_K']) == sorted(row['K'] for row in grid)
            == sorted(expected[grid[0]['index']]['original_candidate_K']), 'Original fixed grid/generation metadata mismatch')
        selected = min(grid,key=lambda row:(row['new_BIC'],row['K']))
        old_selected = min(grid,key=lambda row:(row['old_BIC'],row['K']))
        selections[dataset] = dict(candidate_K=[row['K'] for row in grid],all_candidates_included=True,
            true_K=int(metadata['truth_K']),selected_K=selected['K'],selected_index=selected['index'],
            selected_BIC=selected['new_BIC'],selected_truth_ARI=selected['new_truth_ARI'],selected_conv=selected['new_conv'],
            selected_positive_information=selected['positive_information'],
            selected_independently_reproduced_precision=selected['independently_reproduced_precision'],
            selected_precision_certified=selected['precision_certified'],selected_K_matches_true=selected['K']==metadata['truth_K'],
            old_selected_K=old_selected['K'],old_selected_BIC=old_selected['old_BIC'],
            selection_changed=selected['K']!=old_selected['K'])
        generation_metadata[dataset] = dict(path=str(generation),sha256=sha(generation),metadata=metadata)
    out.mkdir(parents=True,exist_ok=False)
    source_snapshot = out/'SOURCE_SNAPSHOT'
    snapshot_files = dict(engine,**manifests[0]['helper_sha256'])
    snapshot_files[Path(__file__).resolve().relative_to(ROOT).as_posix()] = sha(__file__)
    sealing_helper = Path(reports[0]['sealing_helper']['path'])
    snapshot_files[sealing_helper.relative_to(ROOT).as_posix()] = sha(sealing_helper)
    for source,digest in snapshot_files.items():
        target = source_snapshot/source;target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(ROOT/source,target);require(sha(target)==digest,'Aggregate source snapshot mismatch')
    fields = list(rows(rounds[0]/'COMPARISON_TABLE.csv')[0])+['seed','input_sha256','round']
    buffer = io.StringIO(newline='');writer = csv.DictWriter(buffer,fieldnames=fields,extrasaction='ignore')
    writer.writeheader();writer.writerows(complete)
    temporary = out/'COMPARISON_TABLE.csv.tmp'
    with temporary.open('w',encoding='utf-8-sig',newline='') as stream:
        stream.write(buffer.getvalue());stream.flush();os.fsync(stream.fileno())
    os.replace(temporary,out/'COMPARISON_TABLE.csv')
    atomic_json(out/'MATRIX_REPORT.json',dict(status='complete',sealed=datetime.datetime.now().astimezone().isoformat(),
        scope='All thirty original candidates freshly fitted on exactly the same final engine, in two disjoint sequential rounds.',
        engine_sha256=engine,baseline_engine_sha256=read(baseline/'PLAN.json')['engine_sha256'],
        source_snapshot=str(source_snapshot),snapshot_sha256=snapshot_files,round_evidence=evidence,
        original_plan=str(baseline/'PLAN.json'),original_plan_sha256=sha(baseline/'PLAN.json'),
        candidates=complete,old_conv1_count=sum(r['old_conv']==1 for r in complete),new_conv1_count=sum(r['new_conv']==1 for r in complete),
        precision_certified_count=sum(r['precision_certified'] for r in complete),
        independently_reproduced_precision_count=sum(r['independently_reproduced_precision'] for r in complete),
        recovered_candidates=[r['index'] for r in complete if r['old_conv']!=1 and r['new_conv']==1],
        convergence_regressions=[r['index'] for r in complete if r['old_conv']==1 and r['new_conv']!=1],
        BIC_worsened_by_more_than_1e_6=[r['index'] for r in complete if r['delta_BIC']>1e-6],
        unresolved_candidates=[r['index'] for r in complete if r['new_conv']!=1],
        full_grid_selections=selections,generation_metadata=generation_metadata,
        selected_conv1_ARI1_trueK_datasets=sum(s['selected_conv']==1 and s['selected_truth_ARI']==1
            and s['selected_K_matches_true'] for s in selections.values()),
        final_tests=reports[0]['final_tests'],reviews=reports[0]['reviews'],
        initial_targeted_fixture_failure=reports[0]['initial_targeted_fixture_failure'],
        endpoint_prototypes=reports[0]['endpoint_prototypes'],
        candidate_fit_seconds_sum=sum(r['new_fit_sec'] for r in complete),old_candidate_fit_seconds_sum=sum(r['old_fit_sec'] for r in complete),
        total_logged_seconds_sum=sum(r['fit_logged_sec']+r['audit_logged_sec'] for r in complete),
        peak_process_tree_RSS_bytes=max(r['peak_process_tree_RSS_bytes'] for r in complete),
        per_case_disk_stats={str(r['index']):r['disk_stats'] for r in complete},
        comparison_table=str(out/'COMPARISON_TABLE.csv'),comparison_table_sha256=sha(out/'COMPARISON_TABLE.csv'),
        R_used=False,truth_used_for_fitting=False,manuscript_sha256_unchanged=manifests[0]['manuscript_sha256'],
        timing='Additional precision iterations, repeated K1 initialization, checkpoint writes, and saved-point verification add work. Candidate seconds exclude K1; logger seconds include it. These quality regressions are not an equal-compute speed benchmark.',
        limitations=['Numerical convergence and full-grid BIC selection do not certify global maxima or statistical identifiability.',
            'Public conv=1, self-reported precision_certified, and independently reproduced original information criteria are reported separately.',
            'Nine clean datasets do not provide overlapping-class, misspecification, or inferential coverage validation.',
            'All truth metadata is read after fitting solely for assessment; wrong-K candidates need not have truth ARI=1.',
            'Endpoint prototypes remain separate diagnostics. The prior-floor prototype26 is rejected and never counted as a fresh-fit success.',
            'These results do not replace the original R comparisons, N500, full SICdb, or matched CPU/GPU timing evidence.']))
    atomic_json(out/'STATUS.json',dict(state='sealed',candidates=30,datasets=9,artifacts=['MATRIX_REPORT.json','COMPARISON_TABLE.csv'],
        disk_stats=disk_stats(out),R_used=False))
    print(json.dumps(dict(sealed=str(out),candidates=30,conv1=sum(r['new_conv']==1 for r in complete))),flush=True)


if __name__ == '__main__': main()
