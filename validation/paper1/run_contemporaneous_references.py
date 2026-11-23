"""Selected sequential R reruns and paired Fast controls; preserve every attempt."""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import zipfile
import psutil
from run_logged_job import atomic_json, now

ROOT = Path(__file__).resolve().parents[2]
RSCRIPT = Path(r'C:\Program Files\R\R-4.5.1\bin\Rscript.exe')
ORIGINAL = ROOT/'validation/reports/paper1_n500_20261005'
FROZEN = ROOT/'validation/reports/paper1_20261005_112644/sicdb'

def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(1024**2),b''): h.update(b)
    return h.hexdigest()

def prepare(out):
    import pandas as pd
    out.mkdir(parents=True, exist_ok=False)
    inputs = out/'inputs'; inputs.mkdir()
    tasks = []
    for name, timeout in [('lcmm_linear',600),('mult_linear_linear',7200)]:
        source = ORIGINAL/'cases'/name/'input.csv'
        dest = inputs/f'{name}.csv'; shutil.copy2(source,dest)
        frame = pd.read_csv(dest)
        tasks.append(dict(name=f'R_n500_{name}',method=name,input=str(dest),
            subjects=int(frame.ID.nunique()),rows=len(frame),markers=1 if name=='lcmm_linear' else 2,
            K=2,rep=50,pilot_maxiter=10,final_maxiter=100,minit_maxiter=100,
            seed=20260719 if name=='lcmm_linear' else 20260613,timeout=timeout,
            input_sha256=sha(dest), input_source=str(source),source_sha256=sha(source)))
    for name, key, markers, rep, timeout in [
        ('R_sicdb_n50_core2','n50_core2_r_like_k2_cuda',2,5,900),
        ('R_sicdb_full_core4','full_core4_k2_gpu',4,20,1800)]:
        manifest = json.loads((FROZEN/key/'manifest.json').read_text())
        source = Path(manifest['input'])
        if sha(source) != manifest['input_sha256']: raise ValueError('Frozen input changed')
        columns = manifest['markers']
        data = pd.read_parquet(source,columns=['ID','Time',*columns]) if source.suffix=='.parquet' else pd.read_csv(source,usecols=['ID','Time',*columns])
        data = data.dropna(subset=['ID','Time',*columns]).sort_values(['ID','Time']).reset_index(drop=True)
        data['Time01'] = data.Time/manifest['time_divisor']
        for col in columns:
            scale = manifest['scale'][col]
            data[col] = (data[col]-scale['mean'])/scale['sd']
        if len(data)!=manifest['rows'] or data.ID.nunique()!=manifest['subjects']: raise ValueError('Manifest size mismatch')
        dest = inputs/f'{name}.csv'; data.to_csv(dest,index=False,float_format='%.17g')
        task = dict(name=name,method=f'sicdb_core{markers}',input=str(dest),
            subjects=manifest['subjects'],rows=manifest['rows'],markers=markers,K=2,rep=rep,
            pilot_maxiter=10,final_maxiter=100,minit_maxiter=100,seed=20260703,
            timeout=timeout,input_sha256=sha(dest),input_source=str(source),
            source_sha256=sha(source),transformation='Frozen Fast manifest scaling and Time/72; no further R standardization',
            scale=manifest['scale'])
        tasks.append(task)
    # Short calibration -> small real input -> principal n500 comparison -> bounded full input.
    tasks = [tasks[0],tasks[2],tasks[1],tasks[3]]
    engine = {p.relative_to(ROOT).as_posix():sha(p) for p in sorted((ROOT/'src/fast_lcmm').glob('*.py'))}
    bundle = out/'executed_sources.zip'
    source_files = list((ROOT/'src/fast_lcmm').glob('*.py')) + list((ROOT/'validation/paper1').glob('*.py')) + list((ROOT/'validation/paper1').glob('*.R'))
    source_files += [ROOT/'validation/benchmarks/multi_marker_suite/run_fast_lcmm.py',ROOT/'validation/benchmarks/synthetic_method_suite/run_fast_lcmm.py']
    with zipfile.ZipFile(bundle,'w',zipfile.ZIP_DEFLATED) as z:
        for p in source_files: z.write(p,p.relative_to(ROOT).as_posix())
    protocol = dict(prepared=now(),tasks=tasks,engine_sha256=engine,
        source_archive_sha256=sha(bundle),single_R_worker=True,
        max_process_tree_rss_GiB=3,hard_free_RAM_GiB=1,
        minimum_start_free_RAM_GiB=3.25,R_authorized=True,
        timing='Initialization, pilot search, final refinement, checkpoint overhead and supervisor wall time retained separately',
        work_budget_caveat='R and Fast use different optimizers, start samplers and final refinement; matching rep does not imply identical arithmetic work',
        cancelled_call='Completed calls and their native R objects survive; last in-flight native call has RNG/call/input logs but no completed state',
        temporary_disk='CSV copies and retained per-start RDS/PT; no cleanup or deletion')
    atomic_json(out/'protocol.json',protocol)
    atomic_json(out/'resource_preflight.json',dict(timestamp=now(),available_RAM_bytes=psutil.virtual_memory().available,
        disk_free_bytes=shutil.disk_usage(out).free))
    return protocol

def run_job(out, name, command, timeout, allow_r=False):
    cmd = [sys.executable,str(ROOT/'validation/paper1/run_logged_job.py'),
        '--out',str(out),'--job',name,'--timeout',str(timeout),'--max-rss-gib','3',
        '--sample-seconds','0.5']
    if allow_r: cmd.append('--allow-r')
    cmd += ['--',*command]
    with (out/'controller.log').open('ab',buffering=0) as log:
        code = subprocess.call(cmd,cwd=ROOT,stdout=log,stderr=log,
            creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    state = json.loads((out/'jobs'/name/'status.json').read_text())
    return code,state

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('--prepare-only',action='store_true')
    args=p.parse_args();out=Path(args.out).resolve()
    protocol=json.loads((out/'protocol.json').read_text()) if (out/'protocol.json').exists() else prepare(out)
    if args.prepare_only: print(json.dumps({'prepared':str(out),'task_count':len(protocol['tasks'])}));return 0
    if not all(sha(ROOT/p)==s for p,s in protocol['engine_sha256'].items()):
        raise ValueError('Production engine changed after preparation')
    launch_archive=out/'launch_sources.zip'
    if not launch_archive.exists():
        with zipfile.ZipFile(launch_archive,'w',zipfile.ZIP_DEFLATED) as z:
            for p in sorted((ROOT/'src/fast_lcmm').glob('*.py')):
                z.write(p,p.relative_to(ROOT).as_posix())
            for pattern in ('*.py','*.R'):
                for p in sorted((ROOT/'validation/paper1').glob(pattern)):
                    z.write(p,p.relative_to(ROOT).as_posix())
        atomic_json(out/'launch_manifest.json',dict(started=now(),archive_sha256=sha(launch_archive),
            R_script_sha256=sha(ROOT/'validation/paper1/run_durable_r_reference.R'),
            controller_sha256=sha(Path(__file__)),engine_sha256=protocol['engine_sha256']))
    progress=[]
    for task in protocol['tasks']:
        if sha(Path(task['input']))!=task['input_sha256']:raise ValueError('Prepared input changed')
        name=task['name']
        if (out/'jobs'/name/'status.json').exists():
            state=json.loads((out/'jobs'/name/'status.json').read_text())
            if state['state']=='running': raise RuntimeError('Existing live task; cannot restart')
            row={'task':name,'supervisor':state,'resumed_by_reusing_finished_attempt':True}
        else:
            available=psutil.virtual_memory().available
            if available<3.25*1024**3:
                atomic_json(out/'pipeline_status.json',dict(state='paused_resources',next_task=name,
                    available_RAM_bytes=available,completed=progress,timestamp=now()));return 2
            dest=out/'cases'/name;dest.mkdir(parents=True,exist_ok=False)
            atomic_json(out/'pipeline_status.json',dict(state='running',stage=name,started=now(),completed=progress))
            command=[str(RSCRIPT),'--vanilla',str(ROOT/'validation/paper1/run_durable_r_reference.R'),
                task['input'],str(dest),task['method'],str(task['rep']),str(task['pilot_maxiter']),
                str(task['final_maxiter']),str(task['minit_maxiter']),str(task['seed']),str(task['K'])]
            code,state=run_job(out,name,command,task['timeout'],allow_r=True)
            row={'task':name,'supervisor':state}
        summary=out/'cases'/name/'r_summary.csv'
        if summary.exists():
            with summary.open(encoding='utf-8-sig',newline='') as f:row['metrics']=next(csv.DictReader(f))
        progress.append(row);atomic_json(out/'progress.json',progress)
        print(json.dumps(row),flush=True)
        if row['supervisor']['exit_code'] == 1 and row['supervisor']['stop_reason'] is None:
            atomic_json(out/'pipeline_status.json',dict(state='script_error_requires_inspection',
                stage=name,finished=now(),results=progress));return 1
        if task['method'].startswith('sicdb'):
            control = name.replace('R_','Fast_',1)
            if not (out/'jobs'/control/'status.json').exists():
                if psutil.virtual_memory().available < 3.25*1024**3:
                    atomic_json(out/'pipeline_status.json',dict(state='paused_resources',next_task=control,
                        timestamp=now(),completed=progress));return 2
                atomic_json(out/'pipeline_status.json',dict(state='running',stage=control,started=now(),completed=progress))
                command=[sys.executable,'-u',str(ROOT/'validation/paper1/run_sicdb_case.py'),
                    '--input',task['input_source'],'--out',str(out/'cases'/control),
                    '--k','2','--markers',str(task['markers']),'--rep',str(task['rep']),
                    '--maxiter','10' if task['subjects']==50 else '50',
                    '--minit-maxiter','100','--device','cuda',
                    '--start-strategies','lcmm_gridsearch_like','--seed','20260703']
                code,state=run_job(out,control,command,900)
            else:
                state=json.loads((out/'jobs'/control/'status.json').read_text())
            paired={'task':control,'supervisor':state}
            path=out/'cases'/control/'summary.json'
            if path.exists(): paired['metrics']=json.loads(path.read_text())
            progress.append(paired);atomic_json(out/'progress.json',progress)
            print(json.dumps(paired),flush=True)
        # A bounded native failure is still evidence; continue to independent tasks.
    atomic_json(out/'pipeline_status.json',dict(state='R_attempts_completed',finished=now(),results=progress,
        engine_unchanged=all(sha(ROOT/p)==s for p,s in protocol['engine_sha256'].items())))
    return 0

if __name__=='__main__':raise SystemExit(main())
