"""Public nonlinear validation using the current release, with frozen protocols.

Original archive sources, likelihood checks, inputs and reference BICs remain
unchanged. Use run_full.py --scope nonlinear-archived for the earlier engine.
"""
import argparse
import importlib.util
from pathlib import Path
import subprocess
import sys
import time
from common import ARCHIVE, ROOT, load, write, sha, fresh_out, finish, engine_hashes


def select_cases(rows, selection):
    if not selection:
        return rows
    requested = set(selection.split(','))
    known = {r['label']: r for r in rows}
    chosen = {r['label'] for r in rows if r['label'] in requested or r['group'] in requested}
    if not chosen:
        raise ValueError('Selection matches no public nonlinear case/group')
    def require(name):
        if name in chosen:
            return
        chosen.add(name)
        for key in ('start_case', 'compare_case'):
            if known[name].get(key):
                require(known[name][key])
    for name in list(chosen):
        for key in ('start_case', 'compare_case'):
            if known[name].get(key):
                require(known[name][key])
    return [r for r in rows if r['label'] in chosen]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out')
    p.add_argument('--select', help='Comma-separated frozen case labels or groups')
    p.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    p.add_argument('--timeout-sec', type=float, default=3600)
    p.add_argument('--max-rss-gib', type=float, default=3)
    a = p.parse_args()
    if a.timeout_sec <= 0 or a.max_rss_gib <= 0:
        p.error('Resource budgets must be positive')
    out = fresh_out(a.out, 'current_nonlinear')
    started = time.perf_counter()
    before = engine_hashes()
    original = load(ARCHIVE / 'REPLICATION_PLAN.json')
    rows = select_cases([r for r in original['cases'] if r['mode'] == 'public'], a.select)
    tasks, inputs = [], {}
    error, state, acceptance = None, 'failed', None
    try:
        for row in rows:
            key = row['manifest']
            if key not in inputs:
                m = load(ARCHIVE / key)
                inp = (ARCHIVE / m['input']).resolve()
                if sha(inp) != m['input_sha256']:
                    raise ValueError('Frozen nonlinear input differs: ' + key)
                m['input'] = str(inp)
                target = out / Path(key).name
                write(target, m)
                inputs[key] = dict(path=str(target), input_sha256=m['input_sha256'])
            item = {k: v for k, v in row.items() if k not in ('mode', 'group', 'source', 'expected')}
            item.update(source_root=str(ROOT), manifest=inputs[key]['path'],
                device=a.device, timeout_sec=a.timeout_sec, max_rss_gib=a.max_rss_gib)
            tasks.append(item)
        write(out / 'RUN_PROTOCOL.json', dict(arguments=vars(a),
            release_engine_sha256=before, reference_plan_sha256=sha(ARCHIVE / 'REPLICATION_PLAN.json'),
            immutable_auditor_sha256=sha(ARCHIVE / 'validation/paper1/verify_search_portfolio_case.py'),
            reference_rows=rows, inputs=inputs, R_execution=False, source_root=str(ROOT)))
        write(out / 'EXECUTION_PLAN.json', dict(out=str(out), progress_file='PROGRESS.json', cases=tasks))
        with (out / 'EXECUTION.log').open('w', encoding='utf-8') as log:
            proc = subprocess.run([sys.executable, '-X', 'utf8', '-u',
                str(ARCHIVE / 'validation/paper1/run_search_portfolio_sequence.py'),
                '--plan', str(out / 'EXECUTION_PLAN.json')], cwd=ARCHIVE,
                stdout=log, stderr=subprocess.STDOUT,
                creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        spec = importlib.util.spec_from_file_location('frozen_nonlinear_acceptance', ARCHIVE / 'replicate.py')
        verifier = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(verifier)
        acceptance = verifier.acceptance(out, rows)
        if proc.returncode or acceptance['state'] != 'pass':
            raise RuntimeError('Current nonlinear validation failed; all completed evidence retained')
        state = 'completed'
    except BaseException as exc:
        error = repr(exc)
        raise
    finally:
        finish(out, started, state=state, error=error, source_root=str(ROOT),
            engine_sha256=before, model_source_unchanged=before == engine_hashes(),
            input_checksums=inputs, selected_cases=len(rows), acceptance=acceptance,
            random_seeds={r['label']: r['seed'] for r in rows}, R_jobs=0,
            covered=['Current release: public nonlinear Table5 protocol and saved-state/mode audits'])


if __name__ == '__main__':
    main()
