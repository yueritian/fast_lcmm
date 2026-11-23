"""Compact, read-only progress and measured pilot ETA from durable artifacts."""
import csv
import json
from pathlib import Path
import statistics

ROOT=Path(__file__).resolve().parents[2]/'validation/reports/paper1_R_contemporaneous_20261005'
protocol=json.loads((ROOT/'protocol.json').read_text())
pipeline=ROOT/'pipeline_status.json'
if pipeline.exists():
    state=json.loads(pipeline.read_text());print(json.dumps({'pipeline_state':state['state'],'stage':state.get('stage')},ensure_ascii=False))
for task in protocol['tasks']:
    status=ROOT/'jobs'/task['name']/'status.json'
    if not status.exists():continue
    s=json.loads(status.read_text())
    row={'task':task['name'],'state':s['state'],'elapsed_sec':s.get('elapsed_sec'),
         'peak_RSS_GiB':round(s.get('peak_rss_bytes',0)/1024**3,3),'stop_reason':s.get('stop_reason')}
    path=ROOT/'cases'/task['name']/'progress.csv'
    if path.exists():
        with path.open(encoding='utf-8-sig',newline='') as f:rows=list(csv.DictReader(f))
        pilots=[float(r['elapsed_fit_sec']) for r in rows if r['stage']=='pilot']
        if rows:row['last_completed_stage']=rows[-1]['stage']
        row['completed_pilots']=len(pilots);row['planned_pilots']=task['rep']
        if pilots and s['state']=='running':
            row['median_pilot_sec']=round(statistics.median(pilots),2)
            row['remaining_pilot_minutes_estimate']=round(statistics.median(pilots)*(task['rep']-len(pilots))/60,1)
            row['ETA_scope']='Remaining complete pilots, excludes current partial progress and final refinement'
    print(json.dumps(row,ensure_ascii=False))
