"""Replay declared SICdb protocols with current source; no raw data distribution or R."""
import argparse
import importlib.util
from pathlib import Path
import sys
import time
from common import ROOT, HERE, ARCHIVE, load, sha, write, fresh_out, job, finish, engine_hashes


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode', choices=['sicdb', 'small-real'], default='sicdb')
    p.add_argument('--select')
    p.add_argument('--input', '--sicdb-input', '--sicdb-subset50', type=Path, required=True)
    p.add_argument('--audit-report', '--sicdb-audit-report', type=Path)
    p.add_argument('--authorized-sicdb', action='store_true')
    p.add_argument('--out')
    p.add_argument('--timeout-sec', type=float, default=2400)
    a = p.parse_args()
    if not a.authorized_sicdb:
        p.error('Independent SICdb authorization is required')
    inp = a.input.resolve()
    if a.out:
        target = Path(a.out).resolve()
        if target.is_relative_to(ROOT) and not target.is_relative_to(ROOT/'replication_results'):
            p.error('Keep restricted outputs outside the checkout or in ignored replication_results/')
    spec = importlib.util.spec_from_file_location('frozen_protocol', ARCHIVE/'replicate.py')
    frozen = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(frozen)
    plan = load(ARCHIVE/'REPLICATION_PLAN.json')
    rows = frozen.selected_tasks(plan, a.mode, a.select)
    contracts = {row['manifest']: load(ARCHIVE/row['manifest']) for row in rows}
    for contract in contracts.values():
        frozen.guarded_input(inp, contract, a.audit_report)
    out = fresh_out(a.out, 'current_'+a.mode)
    started = time.perf_counter()
    before = engine_hashes()
    write(out/'CURRENT_RELEASE_CONTEXT.json', dict(engine_selection='current', source=str(ROOT),
        source_sha256=before, seed_per_case={r['label']: r['seed'] for r in rows},
        input_sha256=sha(inp), protocol_sha256=sha(ARCHIVE/'REPLICATION_PLAN.json'),
        tasks=rows, R_jobs=0, restricted=True, published_results_overwritten=False))
    manifests = {}
    for name, contract in contracts.items():
        contract.update(input=str(inp), input_sha256=sha(inp))
        target = out/Path(name).name
        write(target, contract)
        manifests[name] = target
    error = None
    completed = []
    try:
        for row in rows:
            label = row['label']
            case = out/label
            manifest = manifests[row['manifest']]
            command = [sys.executable, '-X', 'utf8', ARCHIVE/'validation/paper1/audit_optimizer_run.py',
                '--events', out/(label+'_checkpoints'), '--source-root', ROOT,
                ARCHIVE/'validation/paper1/run_search_portfolio_case.py',
                '--manifest', manifest, '--out', case, '--source-root', ROOT,
                '--seed', row['seed'], '--ng', row['K'], '--rep', row['rep'],
                '--maxiter', row['maxiter'], '--minit-maxiter', row['minit_maxiter'],
                '--device', row['device']]
            if row.get('start_case'):
                command += ['--start-result', out/row['start_case']/'fitted_result.pt']
            if row.get('search_branches', 1) != 1:
                command += ['--search-branches', row['search_branches']]
            job(out, label, command, a.timeout_sec,min_available_gib=3.25 if row['device']=='cuda' else 2.75)
            audit = [sys.executable, '-X', 'utf8', ARCHIVE/'validation/paper1/verify_search_portfolio_case.py',
                '--case', case, '--manifest', manifest, '--source-root', ROOT]
            if row.get('compare_case'):
                audit += ['--compare-case', out/row['compare_case']]
            if row.get('controlled_same_start'):
                audit += ['--require-same-start']
            job(out, label+'_audit', audit, a.timeout_sec)
            if row.get('search_branches', 1) == 2:
                job(out, label+'_modes', [sys.executable, '-X', 'utf8',
                    ARCHIVE/'validation/paper1/verify_retained_modes.py', '--case', case,
                    '--manifest', manifest, '--source-root', ROOT], a.timeout_sec)
            result, checked = load(case/'RESULT.json'), load(case/'VERIFIED.json')
            completed.append(dict(case=label, result=result, audit=checked,
                expected_BIC=row['expected']['BIC'],
                BIC_difference=result['BIC']-row['expected']['BIC']))
            write(out/'CURRENT_PROGRESS.json', completed)
            if result['conv'] != 1 or checked['audit_pass'] is not True:
                raise RuntimeError(label+' did not pass numerical audit; retained for review')
    except BaseException as exc:
        error = repr(exc)
        raise
    finally:
        historical = frozen.acceptance(out, rows)
        finish(out, started, state='failed' if error else 'completed', error=error,
            engine_selection='current', input_sha256=sha(inp), R_jobs=0,
            restricted=True, results=completed, historical_numeric_comparison=historical['state'],
            model_source_unchanged=before == engine_hashes())


if __name__ == '__main__':
    main()
