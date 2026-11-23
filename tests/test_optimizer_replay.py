"""Checkpoint replay requires unchanged data and reuses complete stages."""
import json
import hashlib
from pathlib import Path
import subprocess
import sys

import pytest


ROOT = Path(__file__).resolve().parents[1]
DRIVER = '''
import argparse, importlib, json, pandas as pd, torch
parser = argparse.ArgumentParser()
parser.add_argument('--input'); parser.add_argument('--out')
args = parser.parse_args()
torch.set_num_threads(1); torch.manual_seed(18031)
module = importlib.import_module('fast_lcmm._multlcmm')
data = pd.read_csv(args.input)
tensors = module._prepare_multivariate(data, 'Y + Y2 ~ Time', 'ID', '~ 1',
    torch.device('cpu'), tensor_dtype=torch.float64, standardize_y=False)
for repeat in range(2):
    model = module.CommonLatentProcessLCMM(1, 2, 1, 2, link_names=['linear']*2,
        link_kwargs=[{'trainable': True}]*2).double()
    model.fit_links(data[['Y', 'Y2']].to_numpy())
    result = module._fit_one(model, tensors, 2, 1e-5, optimizer_strategy='staged')
    print(json.dumps({'loglik': result[0], 'niter': result[2]}), flush=True)
'''


@pytest.mark.parametrize('change_input', [False, True])
def test_checkpoint_replay_checks_inputs_and_preserves_nested_stage_order(tmp_path, change_input):
    driver = tmp_path/'driver.py'; driver.write_text(DRIVER, encoding='utf-8')
    data = tmp_path/'input.csv'
    data.write_text('ID,Time,Y,Y2\n0,0,1,2\n0,1,2,2.5\n1,0,-1,-.5\n1,1,0,.2\n', encoding='utf-8')
    events = tmp_path/'first'; replay = tmp_path/'replay'
    command = [sys.executable, str(ROOT/'validation/paper1/audit_optimizer_run.py')]
    def run(directory, extra):
        return subprocess.run([*command, '--events', str(directory), *extra, str(driver),
            '--input', str(data), '--out', str(directory/'results')], cwd=ROOT,
            text=True, capture_output=True, timeout=60)
    first = run(events, [])
    assert first.returncode == 0, first.stderr
    if change_input: data.write_text(data.read_text().replace('1,2\n', '1,3\n'), encoding='utf-8')
    second = run(replay, ['--resume-checkpoints', str(events)])
    if change_input:
        assert second.returncode != 0
        assert 'unchanged, hashed fitting data' in second.stderr
    else:
        assert second.returncode == 0, second.stderr
        rows = [json.loads(line) for line in (replay/'events.jsonl').read_text().splitlines()]
        resumed = [r for r in rows if r['event'] == 'optimizer_resumed']
        assert len(resumed) == 2
        assert all(r['stage'] == 'start' for r in resumed)
        assert resumed[1]['ordinal'] > resumed[0]['subtree_last_ordinal']
        old = [json.loads(line) for line in (events/'events.jsonl').read_text().splitlines()]
        old_final = [r for r in old if r['event'] == 'optimizer_finished' and r['stage'] == 'start']
        assert [r['loglik'] for r in resumed] == [r['loglik'] for r in old_final]
        for directory, records in [(events, old), (replay, rows)]:
            for row in records:
                if row['event'] not in {'optimizer_begin', 'optimizer_finished', 'optimizer_resumed'}:
                    continue
                suffix = 'initial' if row['event'] == 'optimizer_begin' else 'finished'
                checkpoint = directory/f"{row['ordinal']:04d}_{row['stage']}_{suffix}.pt"
                assert row['checkpoint_sha256'] == hashlib.sha256(checkpoint.read_bytes()).hexdigest()
        third = run(tmp_path/'third', ['--resume-checkpoints', str(replay)])
        assert third.returncode == 0, third.stderr
        third_rows = [json.loads(line) for line in (tmp_path/'third/events.jsonl').read_text().splitlines()]
        third_resumed = [r for r in third_rows if r['event'] == 'optimizer_resumed']
        assert len(third_resumed) == 2
        assert [r['original_elapsed_sec'] for r in third_resumed] == [r['elapsed_sec'] for r in old_final]


@pytest.mark.parametrize('damage', ['missing_driver_digest', 'changed_driver',
    'missing_checkpoint_digest', 'changed_initial', 'changed_finished'])
def test_replay_rejects_unverifiable_or_changed_checkpoints(tmp_path, damage):
    driver = tmp_path/'driver.py'; driver.write_text(DRIVER, encoding='utf-8')
    data = tmp_path/'input.csv'
    data.write_text('ID,Time,Y,Y2\n0,0,1,2\n0,1,2,2.5\n1,0,-1,-.5\n1,1,0,.2\n', encoding='utf-8')
    first = tmp_path/'first'; replay = tmp_path/'replay'
    def run(directory, extra):
        return subprocess.run([sys.executable, str(ROOT/'validation/paper1/audit_optimizer_run.py'),
            '--events', str(directory), *extra, str(driver), '--input', str(data),
            '--out', str(directory/'results')], cwd=ROOT, text=True, capture_output=True, timeout=60)
    initial = run(first, [])
    assert initial.returncode == 0, initial.stderr
    event_path = first/'events.jsonl'
    rows = [json.loads(line) for line in event_path.read_text().splitlines()]
    begin = next(row for row in rows if row['event'] == 'optimizer_begin' and row['stage'] == 'start')
    if damage == 'missing_driver_digest':
        context_path = first/'SOURCE_CONTEXT.json'
        context = json.loads(context_path.read_text()); context.pop('script_sha256')
        context_path.write_text(json.dumps(context), encoding='utf-8')
    elif damage == 'changed_driver':
        driver.write_text(DRIVER+'\n# changed driver\n', encoding='utf-8')
    elif damage == 'missing_checkpoint_digest':
        for row in rows:
            if row['event'] == 'optimizer_finished': row.pop('checkpoint_sha256')
        event_path.write_text(''.join(json.dumps(row)+'\n' for row in rows), encoding='utf-8')
    else:
        suffix = 'initial' if damage == 'changed_initial' else 'finished'
        checkpoint = first/f"{begin['ordinal']:04d}_start_{suffix}.pt"
        # Torch accepts trailing bytes; the old loader would miss this damage.
        with checkpoint.open('ab') as stream: stream.write(b'changed-checkpoint')
    result = run(replay, ['--resume-checkpoints', str(first)])
    assert result.returncode != 0
    message = ('same validation driver' if damage in {'missing_driver_digest', 'changed_driver'}
               else 'recorded initial and final checkpoint digests' if damage == 'missing_checkpoint_digest'
               else 'Checkpoint digest mismatch')
    assert message in result.stderr
    if (replay/'events.jsonl').exists():
        assert 'optimizer_resumed' not in (replay/'events.jsonl').read_text()


@pytest.mark.parametrize('change', ['none','preprocessing','input'])
def test_manifest_replay_binds_preprocessing_and_referenced_input(tmp_path, change):
    # Same tiny fitting workflow, with input and time transformation supplied
    # by a manifest rather than --input. Replay must bind both files.
    driver_text = DRIVER.replace("parser.add_argument('--input');", "parser.add_argument('--manifest');")
    driver_text = driver_text.replace('data = pd.read_csv(args.input)',
        "manifest = json.loads(open(args.manifest, encoding='utf-8').read())\n"
        "data = pd.read_csv(manifest['input'])\n"
        "data['Time'] = data['Time']/manifest['time_divisor']")
    driver = tmp_path/'manifest_driver.py'; driver.write_text(driver_text,encoding='utf-8')
    data = tmp_path/'input.csv'
    data.write_text('ID,Time,Y,Y2\n0,0,1,2\n0,1,2,2.5\n1,0,-1,-.5\n1,1,0,.2\n',encoding='utf-8')
    manifest = tmp_path/'manifest.json'
    manifest.write_text(json.dumps({'input':str(data),'time_divisor':1}),encoding='utf-8')
    def run(directory,extra):
        return subprocess.run([sys.executable,str(ROOT/'validation/paper1/audit_optimizer_run.py'),
            '--events',str(directory),*extra,str(driver),'--manifest',str(manifest),
            '--out',str(directory/'results')],cwd=ROOT,text=True,capture_output=True,timeout=60)
    first = tmp_path/'first'; replay = tmp_path/'replay'
    initial = run(first,[])
    assert initial.returncode == 0,initial.stderr
    context = json.loads((first/'SOURCE_CONTEXT.json').read_text())
    assert set(context['input_sha256_by_argument']) == {'--manifest','--manifest:input'}
    if change == 'preprocessing':
        manifest.write_text(json.dumps({'input':str(data),'time_divisor':2}),encoding='utf-8')
    elif change == 'input':
        data.write_text(data.read_text().replace('1,2\n','1,3\n'),encoding='utf-8')
    result = run(replay,['--resume-checkpoints',str(first)])
    if change == 'none':
        assert result.returncode == 0,result.stderr
        assert 'optimizer_resumed' in (replay/'events.jsonl').read_text()
    else:
        assert result.returncode != 0
        assert 'unchanged, hashed fitting data' in result.stderr


@pytest.mark.parametrize('skip_kind', ['none', 'parameter_limit'])
def test_linear_precision_checkpoints_replay_none_and_skip_results(tmp_path, skip_kind):
    # Optional precision stages legitimately return None or a skip dictionary.
    # Both must preserve checkpoints and replay without indexing a tuple.
    driver_text = DRIVER.replace('module.CommonLatentProcessLCMM(1, 2, 1, 2',
        'module.CommonLatentProcessLCMM(21, 2, 1, 2' if skip_kind=='parameter_limit'
        else 'module.CommonLatentProcessLCMM(1, 2, 1, 2')
    driver_text = driver_text.replace(
        "result = module._fit_one(model, tensors, 2, 1e-5, optimizer_strategy='staged')",
        ("model = model.float()\n    " if skip_kind=='none' else '')
        + "stationarity = importlib.import_module('fast_lcmm._stationarity')\n    "
        + "result = stationarity.polish_linear_stationarity(model, tensors, 1e-5)")
    driver_text = driver_text.replace(
        "print(json.dumps({'loglik': result[0], 'niter': result[2]}), flush=True)",
        "print(json.dumps(result), flush=True)")
    driver=tmp_path/'precision_driver.py'; driver.write_text(driver_text,encoding='utf-8')
    data=tmp_path/'input.csv'
    data.write_text('ID,Time,Y,Y2\n0,0,1,2\n0,1,2,2.5\n1,0,-1,-.5\n1,1,0,.2\n',encoding='utf-8')
    def run(directory, extra):
        return subprocess.run([sys.executable,str(ROOT/'validation/paper1/audit_optimizer_run.py'),
            '--events',str(directory),*extra,str(driver),'--input',str(data),
            '--out',str(directory/'results')],cwd=ROOT,text=True,capture_output=True,timeout=60)
    first=tmp_path/'first';replay=tmp_path/'replay'
    initial=run(first,[]);assert initial.returncode==0,initial.stderr
    repeated=run(replay,['--resume-checkpoints',str(first)])
    assert repeated.returncode==0,repeated.stderr
    records=[json.loads(line) for line in (replay/'events.jsonl').read_text().splitlines()]
    resumed=[r for r in records if r['event']=='optimizer_resumed']
    assert len(resumed)==2
    assert all(r['stage']=='linear_precision' for r in resumed)
    assert all(r['return_kind']==('none' if skip_kind=='none' else 'dict') for r in resumed)
    assert all(r['converged'] is None and r['niter']==0 for r in resumed)
    for row in resumed:
        checkpoint=replay/f"{row['ordinal']:04d}_linear_precision_finished.pt"
        assert row['checkpoint_sha256']==hashlib.sha256(checkpoint.read_bytes()).hexdigest()
