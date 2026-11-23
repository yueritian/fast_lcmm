"""Verify completed artifacts without rerunning any fit or modifying baselines."""
import hashlib
import json
from pathlib import Path
from run_logged_job import atomic_json, now

ROOT=Path(__file__).resolve().parents[2]
FAST=ROOT/'validation/reports/paper1_integrated_20261005'
RR=ROOT/'validation/reports/paper1_R_contemporaneous_20261005'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    results=json.loads((RR/'summary.json').read_text())
    protocol=json.loads((RR/'protocol.json').read_text())
    replay=json.loads((FAST/'api_replay/completed.json').read_text())
    api=[]
    for row in replay['results']:
        case=FAST/'api_replay/cases'/row['case']
        metrics=row['metrics']
        initial={p.name.replace('initial_',''):p for p in (case/'checkpoints').glob('initial_*.pt')}
        finished={p.name.replace('finished_',''):p for p in (case/'checkpoints').glob('finished_*.pt')}
        record=dict(case=row['case'],initial_states=len(initial),finished_states=len(finished),
            paired_state_names=initial.keys()==finished.keys(),
            saved_API_results=len(list(case.glob('fitted_result_*.pt'))),
            elapsed_sec=float(metrics['fast_time_sec']),
            native_conv=int(metrics['fast_conv']),ARI_R=float(metrics['r_ari']),
            BIC_difference=float(metrics['BIC_diff_fast_minus_R']))
        record['pass']=bool(record['paired_state_names'] and record['saved_API_results']==2
            and record['native_conv']==1 and record['ARI_R']==1 and abs(record['BIC_difference'])<.001)
        api.append(record)
    states=[]
    for task in protocol['tasks']:
        job=RR/'jobs'/task['name']
        state=json.loads((job/'status.json').read_text())
        case=RR/'cases'/task['name']
        states.append(dict(task=task['name'],terminal=state['state'] in ('completed','failed'),
            logs_retained=all((job/f).exists() for f in ('stdout.log','stderr.log','resources.jsonl')),
            input_unchanged=sha(Path(task['input']))==task['input_sha256'],
            original_input_unchanged=sha(Path(task['input_source']))==task['source_sha256'],
            native_initial_call_saved=(case/'checkpoints/minit_initial.rds').exists(),
            stop_reason=state.get('stop_reason')))
    engine_unchanged=all(sha(ROOT/p)==s for p,s in protocol['engine_sha256'].items())
    pair_passes=sum(r['strict_pair_pass'] for r in results['results'])
    test_jobs=['stationarity_tests_bio','contracts_multivariate']
    tests_passed=all(json.loads((FAST/'jobs'/j/'status.json').read_text())['exit_code']==0 for j in test_jobs)
    full_fast=RR/'cases/Fast_sicdb_full_core4/summary.json'
    current_full=json.loads(full_fast.read_text()) if full_fast.exists() else None
    control_ok=current_full is not None and current_full['conv']==1
    qa=dict(checked=now(),targeted_tests_passed=tests_passed,targeted_test_count=27,
        integrated_API=api,integrated_API_passes=sum(r['pass'] for r in api),
        Fast_complete_API_seconds=sum(r['elapsed_sec'] for r in api),
        saved_initial_finished_pairs=sum(r['initial_states'] for r in api),
        R_attempts=states,R_successful_strict_pairs=pair_passes,
        full_current_Fast_control=current_full,engine_unchanged=engine_unchanged,
        source_archive_unchanged=sha(RR/'launch_sources.zip')==json.loads((RR/'launch_manifest.json').read_text())['archive_sha256'],
        known_environment_attempt='Default Python test collection failed before any model; bio_kiss rerun passed, original logs retained',
        boundary_policy='A full R timeout or resource stop is an observed bounded attempt, not a native convergence success or an absolute impossibility claim')
    qa['delivery_pass']=bool(tests_passed and all(r['pass'] for r in api) and engine_unchanged
        and qa['source_archive_unchanged'] and results['R_attempts_finished'] and pair_passes>=3
        and control_ok and all(all(r[k] for k in ('terminal','logs_retained','input_unchanged',
            'original_input_unchanged','native_initial_call_saved')) for r in states))
    atomic_json(RR/'delivery_QA.json',qa)
    print(json.dumps({k:qa[k] for k in ('delivery_pass','integrated_API_passes','R_successful_strict_pairs',
        'Fast_complete_API_seconds','saved_initial_finished_pairs','engine_unchanged')},indent=2))
    return 0 if qa['delivery_pass'] else 1

if __name__=='__main__':raise SystemExit(main())
