"""Sequential saved-model verification from an explicit manifest, durable logs."""
from pathlib import Path
import argparse,json,subprocess,sys
ROOT=Path(__file__).resolve().parents[2]
p=argparse.ArgumentParser();p.add_argument('--manifest',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
a=p.parse_args();a.out.mkdir(exist_ok=True,parents=True)
records=[]
for case in json.loads(a.manifest.read_text(encoding='utf-8')):
 command=[sys.executable,'-X','utf8',str(ROOT/'replication/logged_job.py'),'--out',str(a.out.resolve()),
    '--job',case['id'],'--timeout','600','--max-rss-gib','3','--',sys.executable,'-X','utf8',
    str(ROOT/'replication/inference/check_saved_inference.py'),'--model',str((ROOT/case['model']).resolve()),
    '--input',str((ROOT/case['input']).resolve()),'--out',str((a.out/case['id']).resolve()),'--require-ok']
 if case.get('finite_difference',True):command+=['--finite-difference']
 if case.get('scaled'):command+=['--scaled-differences']
 if case.get('chunk_units'):command+=['--chunk-units',str(case['chunk_units'])]
 if case.get('allow_weak_inference'):command+=['--allow-weak-inference']
 if case.get('expected_status'):command+=['--expected-status',case['expected_status']]
 code=subprocess.run(command,cwd=ROOT).returncode
 records.append(dict(id=case['id'],exit_code=code))
 temp=a.out/'FINAL_MATRIX.json.partial'
 temp.write_text(json.dumps(records,indent=2),encoding='utf-8');temp.replace(a.out/'FINAL_MATRIX.json')
 if code:raise SystemExit(code)
