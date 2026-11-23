"""Seal only completed, input-bound, independently certified validation work."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import re
import subprocess
import sys
from run_search_portfolio_case import atomic_json,sha256

ROOT=Path(__file__).resolve().parents[2]


def read(path):return json.loads(path.read_text(encoding='utf-8-sig'))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',required=True)
    args=parser.parse_args()
    root=Path(args.root).resolve()
    subprocess.run([sys.executable,'-X','utf8','validation/paper1/compare_end_to_end_history.py','--root',str(root)],check=True,stdout=subprocess.DEVNULL)
    subprocess.run([sys.executable,'-X','utf8','validation/paper1/summarize_end_to_end_validation.py','--root',str(root)],check=True,stdout=subprocess.DEVNULL)
    report=read(root/'VALIDATION_REPORT.json')
    if report['state']!='completed':raise ValueError('All planned fits must pass first')
    for key in ('source_snapshot_unchanged','current_production_source_unchanged','validation_helpers_unchanged','paper_unchanged'):
        if not report[key]:raise ValueError('Frozen evidence differs: '+key)
    if report['R_execution']:raise ValueError('R execution was not authorized for this stage')
    evidence=[]
    for plan_name in ('NONLINEAR_PLAN.json','FULL_PLAN.json'):
        for task in read(root/plan_name)['cases']:
            label=task['label'];case=root/label
            result=read(case/'RESULT.json');audit=read(case/'VERIFIED.json')
            if sha256(case/'fitted_result.pt')!=audit['result_sha256']:
                raise ValueError('Saved model changed after verification: '+label)
            context=read(case/'CONTEXT.json')
            if sha256(Path(context['input_path']))!=context['input_sha256']:
                raise ValueError('Input changed after verification: '+label)
            events=[json.loads(line) for line in (root/(label+'_checkpoints')/'events.jsonl').read_text().splitlines() if line.strip()]
            begins=[event for event in events if event.get('stage')=='start' and event.get('event')=='optimizer_begin']
            finishes=[event for event in events if event.get('stage')=='start' and event.get('event')=='optimizer_finished']
            expected=context['effective_rep']
            if len(begins)!=len(finishes) or len(begins)>expected:
                raise ValueError('Optimizer call budget/checkpoint accounting failed: '+label)
            mode_search=result.get('diagnostics',{}).get('mode_search',{})
            declared=mode_search.get('optimized_start_count')
            if declared is not None and declared!=len(begins):
                raise ValueError('Declared optimizer calls differ from durable events: '+label)
            evidence.append({'case':label,'K':task['K'],'rep_budget':expected,'actual_optimizer_calls':len(begins),
                'all_calls_finished':True,'primary_audit_pass':audit['audit_pass'],
                'saved_result_sha256':audit['result_sha256'],
                'input_sha256':context['input_sha256'],
                'retained_modes_audit':read(case/'MODES_VERIFIED.json') if task['search_branches']==2 else None})
    regression=read(root/'jobs/validation_information_regression/status.json')
    text=(root/'jobs/validation_information_regression/stdout.log').read_text()
    match=re.search(r'(\d+) passed',text)
    if regression['state']!='completed' or not match or int(match.group(1))!=7:
        raise ValueError('Independent information regression is incomplete')
    history=read(root/'HISTORICAL_COMPARISON.json')
    regressions=[row for row in history['cases'] if row['delta_BIC']>1e-6]
    report.update(state='completed_for_this_scope',work_accounting=evidence,
        historical_comparison=history,objective_regressions_to_previous_workflow=regressions,
        validation_regression_tests={'passed':7,'log':regression['stdout']},
        production_engine_modified_this_stage=False,
        clinical_fit_speed_target_used=False,
        decision='All planned original-row numerical audits pass; inspect any reported workflow objective regression separately.',
        known_coverage={'nonlinear':['Beta control N60/L300/M2 K1,K2,K3 with quadratic time',
                                    'Original Beta difficult N50/L1177/M2 K1,K2,K3',
                                    'Spline N500/L11766/M2 K1,K2,K3'],
                        'full_hourly_SICdb':'N6017/L237249/M4; K1, matched K2 pair, native K2->3->4->5 expansion',
                        'full_matrix_on_current_source':False},
        limitation_note='Validation confirms the named cases and preserves every failure; finite starts do not guarantee a global optimum or universal convergence.')
    atomic_json(root/'VALIDATION_REPORT.json',report)
    atomic_json(root/'STATUS.json',{'state':report['state'],'counts':report['counts'],
        'unresolved_numerical_failures':report['failures'],
        'objective_regressions_to_previous_workflow':regressions,
        'paper_modified':False,'R_execution':False})
    print(json.dumps({'state':report['state'],'counts':report['counts'],
        'objective_regressions_to_previous_workflow':regressions,'tests':7},ensure_ascii=False))


if __name__=='__main__':main()
