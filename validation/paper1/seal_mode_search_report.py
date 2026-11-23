"""Seal bounded mode-search validation without changing fits or manuscripts."""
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
    retained = read(root/'RETAINED_MANIFEST.json')
    for entry in retained:
        if digest(repository/entry['path']) != entry['sha256']:
            raise ValueError('Retained file changed after validation: '+entry['path'])
    job = read(root/'jobs/full_regression_retained_source/status.json')
    if job['state'] != 'completed' or job['exit_code'] != 0:
        raise ValueError('A complete passing final suite is required')
    stdout = Path(job['stdout']).read_text(encoding='utf-8', errors='replace')
    passed = int(re.findall(r'(\d+) passed', stdout)[-1])
    skip_matches = re.findall(r'(\d+) skipped', stdout)
    skipped = int(skip_matches[-1]) if skip_matches else 0
    rows, mode_audits = [], []
    for case in sorted(root.iterdir()):
        if not case.is_dir() or not (case/'RESULT.json').is_file():
            continue
        result, context, audit = (read(case/name) for name in ('RESULT.json', 'CONTEXT.json', 'VERIFIED.json'))
        if not audit['audit_pass'] or result['conv'] != 1:
            raise ValueError('An included saved fit is not independently certified: '+case.name)
        if digest(case/'fitted_result.pt') != audit['result_sha256']:
            raise ValueError('A result changed after independent audit')
        if context['engine_sha256'] != audit['audit_engine_sha256']:
            raise ValueError('Fitting and verification sources differ')
        mode = result['diagnostics'].get('mode_search', {})
        comparison = audit.get('comparison') or {}
        owned_job = read(root/'jobs'/case.name/'status.json')
        branch_count = context['controls'].get('search_branches', 1)
        retained_count = 0
        if branch_count == 2:
            extra = read(case/'MODES_VERIFIED.json')
            if not extra['audit_pass']:
                raise ValueError('A retained mode lacks an independent certificate')
            retained_count = extra['retained_count']
            mode_audits.extend(dict(case=case.name, **item) for item in extra['modes'])
        rows.append({'case': case.name, 'source': Path(context['source_root']).name,
            'N': result['N'], 'L': result['L'], 'M': result['M'], 'K': result['K'],
            'seed': result['seed'], 'search_branches': branch_count,
            'rep': context['effective_rep'], 'start_maxiter': context['effective_maxiter'],
            'optimizer_calls': mode.get('optimized_start_count'),
            'primary_budget': mode.get('primary_optimizer_budget'),
            'alternate_budget': mode.get('alternate_optimizer_budget'),
            'retained_alternatives': retained_count,
            'loglik': result['loglik'], 'BIC': result['BIC'], 'conv': result['conv'],
            'fit_sec': result['fit_elapsed_sec'], 'peak_rss_bytes': owned_job['peak_rss_bytes'],
            'full_score': audit['max_abs_original_total_score'],
            'min_information': audit['min_information_eigenvalue'],
            'same_B': comparison.get('same_initialization_result'),
            'same_budget_controls': comparison.get('same_fit_controls'),
            'delta_BIC': comparison.get('delta_BIC'), 'ARI_to_reference': comparison.get('ARI'),
            'independent_audit': True, 'result_sha256': audit['result_sha256']})
    with (root/'COMPARISON_TABLE.csv').open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    old = read(root.parent/'split_reference_resolution_20261012_143000/OPTIMIZATION_REPORT.json')
    for name, expected in old['paper_sha256_unchanged'].items():
        if digest(repository/name) != expected:
            raise ValueError('A manuscript changed during software work')
    evidence = []
    for seed, prefix in [(20260703, 'mode3_low'), (20260704, 'mode3_s04'), (20260705, 'mode3_s05')]:
        for k in (3, 4, 5):
            value = next(row for row in rows if row['case'] == f'{prefix}_K{k}')
            evidence.append(dict(seed=seed, K=k, BIC=value['BIC'],
                                 delta_BIC=value['delta_BIC'], fit_sec=value['fit_sec']))
    if any(item['delta_BIC'] > 1e-8 for item in evidence):
        raise ValueError('Low-budget acceptance requires no tested K regression')
    ablation = next(row for row in rows if row['case'] == 'single_same_K4_K5')
    if not ablation['same_B'] or not ablation['same_budget_controls']:
        raise ValueError('The K5 branch ablation must use the identical saved K4')
    jobs = [read(p) for p in (root/'jobs').glob('*/status.json')]
    if any(item.get('r_enabled') for item in jobs):
        raise ValueError('Unexpected R-enabled job')
    report = {'state': 'completed_for_this_stage', 'sealed': now(),
        'decision': 'Retain duplicate-component certification fix and optional search_branches=2. Keep public default search_branches=1.',
        'retained_changes': [
            'Exactly identical effective beta rows cannot certify an identified mixture.',
            'Unperturbed expansion endpoints require positive information, including after floating-point drift.',
            'One certified, posterior-distinct alternative can survive across K with explicit shared optimizer budgets.',
            'Active data/configuration/state integrity checks and per-branch resource/work diagnostics.'],
        'defaults': {'search_branches': 1, 'rep': 20, 'maxiter': 150},
        'counts': {'fits_saved_and_independently_verified': len(rows),
            'alternate_states_independently_verified': len(mode_audits),
            'accepted_source_fits': sum(row['source'] in {'CANDIDATE3_SOURCE', 'RETAINED_SOURCE'} for row in rows)},
        'low_budget': {'N': 50, 'L': 1872, 'M': 2, 'rep': 5, 'maxiter': 10,
            'seeds': [20260703, 20260704, 20260705], 'K': [3, 4, 5],
            'native_workflow_comparisons': evidence,
            'all_tested_K5_regressions_removed': True},
        'same_K4_ablation': {'same_B': True, 'same_budget_controls': True,
            'single_branch_minus_two_branch_BIC': ablation['delta_BIC'],
            'two_branch_improves': ablation['delta_BIC'] > 1e-8},
        'regular_budget': {'rep': 20, 'maxiter': 50, 'seed': 20260703,
            'cases': [row for row in rows if row['case'].startswith('mode3_regular')],
            'note': '20/50 is the comparison setting; the API maxiter default is 150.'},
        'independent_generated_input': {'N': 120, 'L': 1290, 'M': 3, 'K': 3,
            'cases': [row for row in rows if 'holdout' in row['case']],
            'truth_not_supplied_to_fitting': True, 'full_model_selection_study': False},
        'tests': {'passed': passed, 'skipped': skipped, 'full_job': job,
            'initial_full_suite_failures': 3,
            'fixture_adjustment': 'Two fixtures replace the mixture objective with an identified quadratic. They now exclude only the inapplicable duplicate-density guard; scale guards, all numerical assertions, information rechecks and failure accounting remain.',
            'skip_reason': 'Two float32 1e-6 location-shift cases are not reliably representable.'},
        'rejected_prototypes': {'CANDIDATE_SOURCE': read(root/'PROTOTYPE_DECISION.json'),
            'CANDIDATE2_SOURCE': {'status': 'not_retained',
                'reason': 'One alternate optimization call preserved the state but did not provide sufficient split-direction coverage; K5 still regressed.'}},
        'resource_summary': {'fit_peak_rss_bytes': max(row['peak_rss_bytes'] for row in rows),
            'all_job_peak_rss_bytes': max(item.get('peak_rss_bytes') or 0 for item in jobs),
            'actual_sum_fit_seconds': sum(row['fit_sec'] for row in rows),
            'report_disk_bytes_before_sealing': sum(p.stat().st_size for p in root.rglob('*') if p.is_file()),
            'per_fit_optimizer_calls_verified_within_rep': all(
                row['optimizer_calls'] <= row['rep'] for row in rows),
            'resource_limits': {'per_job_RSS_GiB': 3, 'per_case_timeout_sec': 300},
            'timing_claim': 'No acceleration claim. Alternate evaluations, hashing and serialization cost real work; normal-budget K5 can take longer.'},
        'code_review': 'RETAINED_CODE_REVIEW.json',
        'retained_manifest': 'RETAINED_MANIFEST.json',
        'final_source_transition': read(root/'FINAL_SOURCE_TRANSITION.json'),
        'comparison_table': 'COMPARISON_TABLE.csv',
        'retained_mode_certificates': mode_audits,
        'R_execution': False, 'paper_modified': False,
        'global_optimum_claim': False,
        'remaining': ['Reduce search and certification overhead without weakening the original-objective checks.',
            'The 5/10 K4/K5 endpoints retain small likelihood gaps relative to 20/50; no finite multistart budget guarantees a global optimum.',
            'End-to-end Beta/Spline branch search and full SICdb data have not been rerun; their raw expansion density is covered by tests.',
            'Minute-level and supplementary R validation remain deferred.']}
    atomic_json(root/'OPTIMIZATION_REPORT.json', report)
    atomic_json(root/'STATUS.json', {'state': report['state'], 'sealed': report['sealed'],
        'decision': report['decision'], 'R_execution': False, 'paper_modified': False})
    print(json.dumps({'fits': len(rows), 'alternate_certificates': len(mode_audits),
                      'passed_tests': passed, 'report': str(root/'OPTIMIZATION_REPORT.json')}))


if __name__ == '__main__':
    main()
