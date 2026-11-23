"""Audit all n500 outputs without executing any statistical model."""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'validation'))
from run_logged_job import atomic_json, now


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', required=True)
    args = parser.parse_args()
    root = Path(args.root)
    protocol = json.loads((root / 'protocol.json').read_text(encoding='utf-8'))
    completed = json.loads((root / 'completed.json').read_text(encoding='utf-8'))
    rows, checks = [], []
    for name in protocol['cases']:
        case = root / 'cases' / name
        with (case / 'input.csv').open(encoding='utf-8-sig', newline='') as f:
            subjects, observations = set(), 0
            for row in csv.DictReader(f):
                subjects.add(row['ID']); observations += 1
        with (case / 'comparison_summary.csv').open(encoding='utf-8-sig', newline='') as f:
            metrics = next(csv.DictReader(f))
        status = json.loads((root / 'jobs' / name / 'status.json').read_text(encoding='utf-8'))
        manifest = json.loads((case / 'source_manifest.json').read_text(encoding='utf-8'))
        event_path = case / 'start_events.jsonl'
        starts = [json.loads(s) for s in event_path.read_text(encoding='utf-8').splitlines()] if event_path.exists() else []
        finished = [r for r in starts if r['event'] == 'start_finished']
        initial_count = len(list((case / 'checkpoints').glob('initial_*.pt')))
        finished_count = len(list((case / 'checkpoints').glob('finished_*.pt')))
        if initial_count != finished_count or finished_count != len(finished):
            raise ValueError(f'Incomplete checkpoint pairs: {name}')
        for filename, checksum in manifest['sha256'].items():
            if digest(case / filename) != checksum:
                raise ValueError(f'Source changed: {name}/{filename}')
        with (case / 'rep_loglik_trace.csv').open(encoding='utf-8-sig', newline='') as f:
            diagnostics = list(csv.DictReader(f))
        passed = (int(metrics['fast_conv']) == int(float(metrics['r_conv'])) == 1 and
                  float(metrics['r_ari']) == 1 and abs(float(metrics['BIC_diff_fast_minus_R'])) < .001)
        rows.append({'method': name, 'subjects': len(subjects), 'rows': observations,
            'markers': 2 if name.startswith('mult_') else 1, 'K': 2, 'rep': 50, 'maxiter': 10,
            'Fast_seconds': float(metrics['fast_time_sec']), 'archived_R_seconds': float(metrics['r_time_sec']),
            'R_over_Fast_descriptive': float(metrics['speedup_fast_vs_R']),
            'Fast_conv': int(metrics['fast_conv']), 'R_conv': int(float(metrics['r_conv'])),
            'ARI_against_R': float(metrics['r_ari']), 'BIC_difference': float(metrics['BIC_diff_fast_minus_R']),
            'strict_parity_pass': passed, 'peak_RAM_GiB': status['peak_rss_bytes'] / 1024**3,
            'initial_checkpoints': initial_count, 'finished_checkpoints': finished_count,
            'per_start_checkpoints_complete': bool(initial_count and initial_count == finished_count)})
        checks.append({'method': name, 'source_hashes_valid': True, 'job_completed': status['state'] == 'completed',
            'R_disabled': status['r_enabled'] is False, 'per_start_checkpoint_coverage': bool(initial_count),
            'single_precision': sorted({r.get('diagnostics', {}).get('dtype', 'not_in_diagnostics') for r in finished}),
            'rep_trace_rows': len(diagnostics)})
    engine_unchanged = all(digest(ROOT / path) == checksum for path, checksum in protocol['engine_sha256'].items())
    report = {'audited': now(), 'R_execution': False, 'engine_unchanged': engine_unchanged,
        'case_count': len(rows), 'strict_pass_count': sum(r['strict_parity_pass'] for r in rows),
        'all_job_processes_completed': all(c['job_completed'] for c in checks),
        'summed_fit_seconds': sum(r['Fast_seconds'] for r in rows),
        'started': protocol['started'], 'finished': completed['finished'],
        'initial_checkpoints': sum(r['initial_checkpoints'] for r in rows),
        'finished_checkpoints': sum(r['finished_checkpoints'] for r in rows),
        'timing_limit': 'Current Fast and archived R; not a contemporaneous hardware-controlled benchmark',
        'rows': rows, 'checks': checks}
    with (root / 'summary.csv').open('x', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    atomic_json(root / 'audit.json', report)
    print(json.dumps({k: v for k, v in report.items() if k not in ('rows', 'checks')}, ensure_ascii=False))


if __name__ == '__main__':
    main()
