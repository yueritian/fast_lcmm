"""Execute configured single fits, saving, auditing and comparing each in order."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import subprocess
import sys
import traceback
from run_logged_job import atomic_json, now


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--plan',required=True)
    args=parser.parse_args()
    plan=json.loads(Path(args.plan).read_text(encoding='utf-8-sig'))
    root=Path(plan['out'])
    progress=[]
    atomic_json(root/plan['progress_file'],{'state':'running','started':now(),'cases':progress,'R_execution':False})
    try:
        for task in plan['cases']:
            label=task['label']; case=root/label
            command=[sys.executable,'-X','utf8','validation/paper1/audit_optimizer_run.py',
                '--events',str(root/(label+'_checkpoints')),'--source-root',task['source_root'],
                'validation/paper1/run_search_portfolio_case.py','--manifest',task.get('manifest',plan.get('manifest')),
                '--out',str(case),'--source-root',task['source_root'],'--seed',str(task['seed']),
                '--ng',str(task['K']),'--rep',str(task['rep']),'--maxiter',str(task['maxiter']),
                '--minit-maxiter',str(task.get('minit_maxiter',80)),'--device',task.get('device','cpu')]
            if task.get('start_case'): command+=['--start-result',str(root/task['start_case']/'fitted_result.pt')]
            if task.get('search_branches', 1) != 1:
                command+=['--search-branches',str(task['search_branches'])]
            supervisor=[sys.executable,'-X','utf8','validation/paper1/run_logged_job.py',
                '--out',str(root),'--timeout',str(task.get('timeout_sec',300)),
                '--max-rss-gib',str(task.get('max_rss_gib',3)),'--job',label,'--']
            print(json.dumps({'case':label,'phase':'fit_begin','timestamp':now()}),flush=True)
            subprocess.run(supervisor+command,check=True,stdout=subprocess.DEVNULL)
            audit=[sys.executable,'-X','utf8','validation/paper1/verify_search_portfolio_case.py',
                '--case',str(case),'--manifest',task.get('manifest',plan.get('manifest')),'--source-root',task['source_root']]
            if task.get('compare_case'): audit+=['--compare-case',str(root/task['compare_case'])]
            if task.get('controlled_same_start'): audit+=['--require-same-start']
            subprocess.run(supervisor[:-2]+[label+'_verify','--']+audit,check=True,stdout=subprocess.DEVNULL)
            if task.get('search_branches', 1) == 2:
                modes_audit=[sys.executable,'-X','utf8','validation/paper1/verify_retained_modes.py',
                    '--case',str(case),'--manifest',task.get('manifest',plan.get('manifest')),'--source-root',task['source_root']]
                subprocess.run(supervisor[:-2]+[label+'_modes_verify','--']+modes_audit,
                               check=True,stdout=subprocess.DEVNULL)
            result=json.loads((case/'RESULT.json').read_text(encoding='utf-8-sig'))
            verified=json.loads((case/'VERIFIED.json').read_text(encoding='utf-8-sig'))
            item={'case':label,'K':task['K'],'seed':task['seed'],'rep':task['rep'],
                'BIC':result['BIC'],'loglik':result['loglik'],'conv':result['conv'],
                'fit_sec':result['fit_elapsed_sec'],'verified':verified['audit_pass'],
                'full_score':verified['max_abs_original_total_score'],
                'min_information':verified['min_information_eigenvalue'],
                'comparison':verified.get('comparison')}
            progress.append(item)
            atomic_json(root/plan['progress_file'],{'state':'running','cases':progress,'R_execution':False})
            print(json.dumps(item),flush=True)
        atomic_json(root/plan['progress_file'],{'state':'completed','finished':now(),'cases':progress,'R_execution':False})
    except BaseException as exc:
        atomic_json(root/plan['progress_file'],{'state':'failed','finished':now(),'cases':progress,
            'error':str(exc),'traceback':traceback.format_exc(),'R_execution':False})
        raise


if __name__=='__main__': main()
