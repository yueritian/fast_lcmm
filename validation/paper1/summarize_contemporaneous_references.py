"""Summarize executed version, native statuses, durable states, and paired results."""
from __future__ import annotations
import csv
import json
from pathlib import Path
import sys
import pandas as pd
from sklearn.metrics import adjusted_rand_score
from run_logged_job import atomic_json, now

ROOT=Path(__file__).resolve().parents[2]
FAST=ROOT/'validation/reports/paper1_integrated_20261005/api_replay'
RROOT=ROOT/'validation/reports/paper1_R_contemporaneous_20261005'

def main():
    protocol=json.loads((RROOT/'protocol.json').read_text())
    records=[]
    for task in protocol['tasks']:
        name=task['name'];case=RROOT/'cases'/name
        status=RROOT/'jobs'/name/'status.json'
        if not status.exists(): continue
        state=json.loads(status.read_text())
        row=dict(task=name,subjects=task['subjects'],rows=task['rows'],markers=task['markers'],
            K=task['K'],R_process_state=state['state'],R_stop_reason=state.get('stop_reason'),
            R_wall_sec=state.get('elapsed_sec'),R_peak_RSS_GiB=state.get('peak_rss_bytes',0)/1024**3,
            R_initial_call_states=len(list((case/'checkpoints').glob('*_initial.rds'))),
            R_completed_native_states=sum(not p.name.endswith('_initial.rds')
                for p in (case/'checkpoints').glob('*.rds')),
            R_progress_stage=None,R_conv=None,Fast_conv=None,ARI_R=None,BIC_difference=None,
            R_fit_sec=None,Fast_fit_sec=None,fit_time_ratio=None)
        progress=case/'progress.csv'
        if progress.exists():
            rp=pd.read_csv(progress)
            row['R_progress_stage']=str(rp.iloc[-1]['stage'])
            row['R_last_completed_conv']=int(rp.iloc[-1]['conv'])
            row['R_completed_calls']=len(rp)
            row['R_completed_fit_sec']=float(rp.elapsed_fit_sec.sum())
        events=case/'events.log'
        if events.exists(): row['R_last_event']=events.read_text(encoding='utf-8',errors='replace').splitlines()[-1]
        rsummary=case/'r_summary.csv'
        if rsummary.exists():
            rr=pd.read_csv(rsummary).iloc[0]
            row.update(R_conv=int(rr['conv']),R_BIC=float(rr['BIC']),R_fit_sec=float(rr['fit_sec']),
                R_workflow_sec=float(rr['workflow_sec']),
                R_initialization_sec=float(rr['initialization_sec']),R_mixture_sec=float(rr['mixture_sec']),
                R_checkpoint_IO_sec=float(rr['checkpoint_io_sec']))
        if task['method'].startswith('sicdb'):
            fast_case=RROOT/'cases'/name.replace('R_','Fast_',1)
            fp=fast_case/'summary.json'
            if fp.exists():
                ff=json.loads(fp.read_text()); row.update(Fast_conv=ff['conv'],Fast_BIC=ff['BIC'],
                    Fast_fit_sec=ff['elapsed_sec'],Fast_mixture_sec=ff['mixture_elapsed_sec'])
                fpost=pd.read_parquet(fast_case/'posteriors.parquet')
            else: fpost=None
        else:
            fast_case=FAST/'cases'/task['method']
            fp=fast_case/'comparison_summary.csv'
            if fp.exists():
                ff=pd.read_csv(fp).iloc[0]
                row.update(Fast_conv=int(ff['fast_conv']),Fast_BIC=float(ff['fast_BIC']),
                    Fast_fit_sec=float(ff['fast_time_sec']))
                fpost=pd.read_csv(fast_case/f"{task['method']}_fast_postprob.csv")
            else:fpost=None
        if rsummary.exists() and fpost is not None:
            rpost=pd.read_csv(case/'r_postprob.csv')
            fkey='subject_id' if 'subject_id' in fpost else 'ID'
            rkey='subject_id' if 'subject_id' in rpost else 'ID'
            joined=fpost[[fkey,'class']].rename(columns={fkey:'ID','class':'fast_class'}).merge(
                rpost[[rkey,'class']].rename(columns={rkey:'ID','class':'r_class'}),on='ID',validate='one_to_one')
            if len(joined)!=task['subjects']: raise ValueError('Incomplete paired cohort')
            row.update(ARI_R=float(adjusted_rand_score(joined.fast_class,joined.r_class)),
                BIC_difference=row['Fast_BIC']-row['R_BIC'],
                fit_time_ratio=row['R_fit_sec']/row['Fast_fit_sec'])
            row['workflow_time_ratio']=row['R_workflow_sec']/row['Fast_fit_sec']
            row['strict_pair_pass']=bool(row['R_conv']==row['Fast_conv']==1 and row['ARI_R']==1
                and abs(row['BIC_difference'])<.001)
        else:row['strict_pair_pass']=False
        row['timing_scope']='Native R calls vs Fast workflow including checkpoints; not identical starts or optimizer iteration work'
        records.append(row)
    atomic_json(RROOT/'summary.json',dict(summarized=now(),results=records,
        R_attempts_finished=len(records)==len(protocol['tasks']) and all(r['R_process_state']!='running' for r in records),
        scope='Bounded failure is retained as a compute-boundary observation, not a successful speed ratio'))
    pd.DataFrame(records).to_csv(RROOT/'summary.csv',index=False,encoding='utf-8-sig')
    print(json.dumps(records,ensure_ascii=False,indent=2))

if __name__=='__main__':main()
