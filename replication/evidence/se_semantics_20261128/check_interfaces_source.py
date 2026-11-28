"""Exercise explicit weak-information CLI handling without starting R or fitting."""
from pathlib import Path
import json
import os
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'replication_results/se_review_20261128/interface_checks'
OUT.mkdir(parents=True,exist_ok=False)
manifest=json.loads((OUT.parent/'ALL_CASE_MANIFEST.json').read_text('utf-8'))
weak=next(x for x in manifest if x['id']=='final_beta50_difficult')
regular=next(x for x in manifest if x['id']=='final_beta60')
environment=dict(os.environ, PYTHONPATH=str(ROOT/'src'), CUDA_VISIBLE_DEVICES='-1',
                 OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
records=[]


def run(label,command,expected):
    started=time.perf_counter()
    with (OUT/(label+'.stdout.log')).open('w',encoding='utf-8') as stdout, \
         (OUT/(label+'.stderr.log')).open('w',encoding='utf-8') as stderr:
        result=subprocess.run([sys.executable,'-X','utf8',*command],cwd=ROOT,env=environment,
                              stdout=stdout,stderr=stderr,timeout=90)
    records.append(dict(check=label,exit_code=result.returncode,expected_exit_code=expected,
                        elapsed_sec=time.perf_counter()-started,command=command))
    temporary=OUT/'RESULT.json.partial'
    temporary.write_text(json.dumps(records,indent=2),encoding='utf-8')
    os.replace(temporary,OUT/'RESULT.json')
    assert result.returncode==expected,records[-1]


base=[str(ROOT/'replication/inference/check_saved_inference.py'),
      '--model',str(ROOT/weak['model']),'--input',str(ROOT/weak['input']),
      '--require-ok','--expected-status','ok_weak_information']
run('weak_rejected_by_default',base+['--out',str(OUT/'weak_default')],1)
run('weak_explicit_diagnostics',base+['--out',str(OUT/'weak_explicit'),'--allow-weak-inference'],0)
base=[str(ROOT/'replication/inference/prepare_r_endpoint.py'),'--model',str(ROOT/weak['model']),
      '--inference',str(OUT/'weak_explicit/INFERENCE.json')]
run('endpoint_rejected_by_default',base+['--out',str(OUT/'endpoint_default')],1)
run('endpoint_explicit_diagnostics',base+['--out',str(OUT/'endpoint_explicit'),'--allow-weak-inference'],0)
qualification=json.loads((OUT/'endpoint_explicit/INFERENCE_QUALIFICATION.json').read_text('utf-8'))
assert qualification['status']=='ok_weak_information' and qualification['weak_information_explicitly_allowed']
run('example_saved_model',[str(ROOT/'paper/examples/two_marker_example.py'),
    '--model',str(ROOT/regular['model']),'--input',str(ROOT/regular['input']),
    '--out',str(OUT/'example_saved')],0)
assert json.loads((OUT/'example_saved/inference_K2.json').read_text('utf-8'))['status']=='ok'
print(json.dumps({'interface_checks':len(records),'passed':True,'model_fits':0,'R_processes':0}),flush=True)
