"""Seal source, full tests, saved fits and independent audits for this round."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import re

from run_logged_job import atomic_json, now


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report-root', required=True)
    args = parser.parse_args()
    root = Path(args.report_root).resolve()
    repository = Path(__file__).resolve().parents[2]
    manifest = read(root/'CANDIDATE_MANIFEST.json')
    for entry in manifest:
        if digest(repository/entry['path']) != entry['sha256']:
            raise ValueError('Retained source differs from tested mathematical fix: '+entry['path'])
    full_job = read(root/'jobs/retained_full_regression/status.json')
    if full_job['state'] != 'completed' or full_job['exit_code'] != 0:
        raise ValueError('Complete passing regression run is required before sealing')
    stdout = Path(full_job['stdout']).read_text(encoding='utf-8', errors='replace')
    matches = re.findall(r'(\d+) passed', stdout)
    if not matches:
        raise ValueError('Pytest pass count unavailable')
    skipped = re.findall(r'(\d+) skipped', stdout)
    rows = []
    for case in sorted(root.iterdir()):
        if not case.is_dir() or not (case/'RESULT.json').is_file():
            continue
        result, context = read(case/'RESULT.json'), read(case/'CONTEXT.json')
        verification = read(case/'VERIFIED.json')
        if not verification['audit_pass'] or result['conv'] != 1:
            raise ValueError('An included fit lacks a strict original-row certificate: '+case.name)
        if verification['result_sha256'] != digest(case/'fitted_result.pt'):
            raise ValueError('A saved result changed after independent verification: '+case.name)
        if verification['audit_engine_sha256'] != context['engine_sha256']:
            raise ValueError('Fitting and verification engines differ: '+case.name)
        job = read(root/'jobs'/case.name/'status.json')
        comparison = verification.get('comparison') or {}
        initial = context.get('B') or {}
        rows.append({'case': case.name, 'source': Path(context['source_root']).name,
            'N': result['N'], 'L': result['L'], 'M': result['M'], 'K': result['K'],
            'seed': result['seed'], 'rep': context['effective_rep'],
            'start_maxiter': context['effective_maxiter'], 'conv': result['conv'],
            'loglik': result['loglik'], 'BIC': result['BIC'],
            'fit_sec': result['fit_elapsed_sec'], 'peak_rss_bytes': job['peak_rss_bytes'],
            'full_score': verification['max_abs_original_total_score'],
            'min_information': verification['min_information_eigenvalue'],
            'B_sha256': initial.get('sha256'), 'result_sha256': verification['result_sha256'],
            'input_sha256': context['input_sha256'],
            'same_B': comparison.get('same_initialization_result'),
            'same_controls': comparison.get('same_fit_controls'),
            'controlled_same_start_required': comparison.get('controlled_same_start_required'),
            'delta_BIC': comparison.get('delta_BIC'), 'ARI_to_reference': comparison.get('ARI'),
            'independent_audit': True})
    if not rows:
        raise ValueError('No certified results available')
    table = root/'COMPARISON_TABLE.csv'
    with table.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    plan = read(root/'PLAN.json')
    paper = {}
    for filename, expected in plan['paper_hashes'].items():
        actual = digest(repository/filename)
        if actual != expected:
            raise ValueError('A manuscript changed during software work: '+filename)
        paper[filename] = actual
    decisions = {name: read(root/(name+'_DECISION.json'))
                 for name in ('COVERAGE', 'ANCHOR', 'HYBRID', 'RESTART')}
    controlled = [row for row in rows if row['source'] == 'CANDIDATE_SOURCE'
                  and row['controlled_same_start_required']]
    source_hashes = {item['path']: item['sha256'] for item in manifest
                     if item['path'].startswith('src/')}
    jobs = [read(path) for path in (root/'jobs').glob('*/status.json')]
    if any(job.get('r_enabled') for job in jobs):
        raise ValueError('Unexpected R authorization found in a job record')
    low = {k: read(root/f'baseline_low_K{k}'/'RESULT.json') for k in (3, 4, 5)}
    regular = {k: read(root/f'math_default_controlled_K{k}'/'RESULT.json') for k in (3, 4, 5)}
    budget_comparison = [{'K': k, 'low_rep': 5, 'low_maxiter': 10,
        'regular_rep': 20, 'regular_maxiter': 50,
        'low_BIC': low[k]['BIC'], 'regular_BIC': regular[k]['BIC'],
        'regular_minus_low_BIC': regular[k]['BIC']-low[k]['BIC'],
        'interpretation': 'Budget comparison, not an equal-budget algorithm improvement.'}
        for k in (3, 4, 5)]
    report = {'state': 'completed_for_this_stage', 'sealed': now(),
        'retained_change': 'Reference-component perturbations are symmetric in the physical model; a common link/beta location rebase restores identification with transactional state/runtime rollback.',
        'search_quality_status': 'Low-budget search quality remains open; rejected schedules are not retained.',
        'equal_budget_algorithm_acceleration_claim': False,
        'global_optimum_claim': False, 'minute_input_validated_this_round': False,
        'R_execution': False, 'paper_modified': False,
        'counts': {'fits': len(rows), 'strict_original_row_audits_passed': len(rows),
                   'retained_source_same_B_comparisons': len(controlled)},
        'retained_source_comparisons': {'all_delta_BIC_within_1e_minus_8':
            all(abs(row['delta_BIC']) <= 1e-8 for row in controlled),
            'all_classifications_identical': all(row['ARI_to_reference'] == 1. for row in controlled)},
        'budget_comparison': budget_comparison,
        'API_defaults': {'rep': 20, 'maxiter': 150,
            'note': '20/50 is this round normal-budget comparison, not the complete API default.'},
        'fresh_generated_input': {'N': 120, 'L': 1290, 'M': 3, 'tested_K': [1, 2, 3],
            'generator_seed': 20261013, 'no_truth_columns_in_fitting_input': True,
            'controlled_K3_BIC': read(root/'holdout_math_K3/RESULT.json')['BIC'],
            'controlled_comparison': read(root/'holdout_math_K3/VERIFIED.json')['comparison'],
            'full_model_selection_validation': False},
        'tests': {'full_passed': int(matches[-1]), 'full_skipped': int(skipped[-1]) if skipped else 0,
            'full_job': full_job, 'log': str(root/'jobs/retained_full_regression/stdout.log'),
            'skip_reason': 'Float32 1e-6 link shifts are not reliably representable on CPU/CUDA.',
            'initial_validation_order_deviation': decisions['COVERAGE'].get('validation_order_deviation',
                'Coverage fits began before a two-assertion stale amplitude-order test failure was processed. Candidate rejected and restored; all failures and results retained.')},
        'rejected_experiments': decisions,
        'resource_summary': {'fit_peak_rss_bytes': max(row['peak_rss_bytes'] for row in rows),
            'job_peak_rss_bytes': max(job.get('peak_rss_bytes') or 0 for job in jobs),
            'sum_fit_seconds': sum(row['fit_sec'] for row in rows),
            'fit_process_seconds_excluding_tests_and_audits': sum(row['fit_sec'] for row in rows),
            'report_disk_bytes_before_sealing': sum(p.stat().st_size for p in root.rglob('*') if p.is_file()),
            'job_rss_limit_GiB': 3, 'minimum_available_system_RAM_GiB': 1,
            'timing_scope': 'Recorded actual small-data fitting times; no large-data or acceleration inference.'},
        'code_review': 'RETAINED_CODE_REVIEW.json', 'comparison_table': str(table),
        'retained_engine_sha256': source_hashes, 'paper_sha256_unchanged': paper,
        'next_target': 'Evaluate mode retention across K with an explicit total search budget and label-invariant diversity. Preserve full original-likelihood certification, then assess runtime separately.',
        'limitations': ['Only one seed has a fresh 20/50 original/candidate comparison this round.',
            'Fresh synthetic K1-K3 comparisons check numerical behavior and regression, not a complete model-selection study.',
            'Earlier full SICdb/beta validation is not a fresh rerun of this source.',
            'No R supplementation, minute-level validation, paper revision or release packaging in this stage.']}
    atomic_json(root/'OPTIMIZATION_REPORT.json', report)
    atomic_json(root/'STATUS.json', {'state': report['state'], 'sealed': report['sealed'],
        'R_execution': False, 'report': str(root/'OPTIMIZATION_REPORT.json'),
        'source_modified_after_tests': False, 'search_quality_status': report['search_quality_status']})
    print(json.dumps({'fits': len(rows), 'full_tests_passed': int(matches[-1]),
                      'report': str(root/'OPTIMIZATION_REPORT.json')}))


if __name__ == '__main__':
    main()
