"""Shared orchestration only: no likelihood or optimization changes."""
from pathlib import Path
from datetime import datetime, timezone, timedelta
import hashlib
import importlib.metadata as metadata
import json
import os
import subprocess
import sys
import time
from atomic_io import atomic_json

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
ARCHIVE = HERE / 'archive'
if not ARCHIVE.exists():
    ARCHIVE = ROOT / 'paper/replication/fastlcmm_current_20261013_233732'
HIST = ARCHIVE / 'historical'

def load(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))

def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024**2), b''):
            h.update(block)
    return h.hexdigest()

def write(path, value):
    atomic_json(path, value)

def versions():
    result = {'python': sys.version, 'executable': sys.executable}
    for name in ('fast-lcmm', 'torch', 'numpy', 'pandas', 'scipy', 'scikit-learn', 'psutil'):
        try:
            result[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            result[name] = 'not installed as distribution'
    import tomllib
    result['repository_source_version'] = tomllib.loads((ROOT/'pyproject.toml').read_text(encoding='utf-8'))['project']['version']
    result['fast-lcmm_distribution_note'] = 'Installed distribution metadata is diagnostic; each worker records the actually imported engine version, path and hashes'
    return result

def fresh_out(value, label):
    stamp = datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S_%f')
    out = Path(value).resolve() if value else ROOT / 'replication_results' / (label + '_' + stamp)
    out.mkdir(parents=True, exist_ok=False)
    return out

def engine_hashes():
    return {p.name: sha(p) for p in sorted((ROOT / 'src/fast_lcmm').glob('*.py'))}

def wait_for_launch_memory(out, name, threshold=2.75, wait_sec=30, poll_sec=1):
    """Allow bounded OS memory reclamation; never relax the launch threshold."""
    import psutil
    started = time.monotonic()
    available = psutil.virtual_memory().available / 2**30
    waited = False
    while available < threshold:
        waited = True
        elapsed = time.monotonic() - started
        event = dict(job=name, event='waiting', available_GiB=available,
                     threshold_GiB=threshold, elapsed_sec=elapsed, max_wait_sec=wait_sec)
        with (Path(out)/'RESOURCE_WAIT.jsonl').open('a', encoding='utf-8') as stream:
            stream.write(json.dumps(event)+'\n'); stream.flush(); os.fsync(stream.fileno())
        if elapsed >= wait_sec:
            write(Path(out)/'RESOURCE_PAUSE.json', dict(event,
                reason='Free RAM did not recover to the unchanged launch threshold'))
            raise RuntimeError('Insufficient free RAM; completed logs and results retained')
        time.sleep(min(poll_sec, wait_sec-elapsed))
        available = psutil.virtual_memory().available / 2**30
    if waited:
        with (Path(out)/'RESOURCE_WAIT.jsonl').open('a', encoding='utf-8') as stream:
            stream.write(json.dumps(dict(job=name, event='recovered', available_GiB=available,
                threshold_GiB=threshold, elapsed_sec=time.monotonic()-started))+'\n')
            stream.flush(); os.fsync(stream.fileno())
    return available


def job(out, name, command, timeout=1200, max_rss=3, allow_r=False, min_available_gib=2.75):
    wait_for_launch_memory(out, name, threshold=min_available_gib)
    command = [str(x) for x in command]
    wrapped = [sys.executable, '-u', str(HERE / 'logged_job.py'),
               '--out', str(out), '--job', name, '--timeout', str(timeout),
               '--max-rss-gib', str(max_rss), '--sample-seconds', '1']
    if allow_r:
        wrapped.append('--allow-r')
    wrapped += ['--', *command]
    code = subprocess.call(wrapped, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
    final_status = out / 'jobs' / name / 'final_status.json'
    state = load(final_status if final_status.exists() else out / 'jobs' / name / 'status.json')
    if code:
        raise RuntimeError(f'{name} stopped: {state.get("stop_reason")}; retained {out / "jobs" / name}')
    return state

def finish(out, started, **record):
    value = dict(actual_elapsed_sec=time.perf_counter()-started, software_versions=versions(), **record)
    write(out / 'RUN_SUMMARY.json', value)
    print(json.dumps(value, ensure_ascii=False), flush=True)
    return value
