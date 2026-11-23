"""Resume only the missing logged case after checking the measured RAM budget."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import csv

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'validation'))
from run_logged_job import atomic_json, now


def main():
    import psutil
    root = ROOT / 'validation/reports/paper1_n500_logged_20261005'
    free = psutil.virtual_memory().available
    if free < 3.25 * 1024**3:
        raise RuntimeError('Available RAM below the measured 3.25GiB resume budget')
    name = 'lcmm_splines'
    source = ROOT / 'validation/reports/benchmarks/formal_rerun_20260627/main_parity/single_n500_t24_moderate_k2_rep50_maxiter10_rworkers4' / name
    destination = root / 'cases' / name
    destination.mkdir(exist_ok=False)
    hashes = {}
    for path in source.iterdir():
        if path.name in ('input.csv', 'r_summary.csv') or path.name.endswith(('_r_parameters.csv', '_r_postprob.csv')):
            shutil.copy2(path, destination / path.name)
            hashes[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    atomic_json(destination / 'source_manifest.json', {'source': str(source), 'sha256': hashes, 'R_execution': False})
    atomic_json(root / 'resume_protocol.json', {'started': now(), 'available_RAM_GiB': free / 1024**3,
        'minimum_initial_RAM_GiB': 3.25, 'previous_measured_peak_RAM_GiB': 1.75,
        'monitor_stop_available_RAM_GiB': 1, 'R_execution': False,
        'reason': 'Measured child memory leaves over 1GiB plus 0.5GiB margin; original guard 4GiB was conservative'})
    command = [sys.executable, str(ROOT / 'validation/paper1/run_logged_job.py'), '--out', str(root),
        '--job', name, '--timeout', '900', '--max-rss-gib', '4', '--', sys.executable, '-u',
        str(ROOT / 'validation/paper1/run_n500_cached_parity_logged_v2.py'), '--child', '--out', str(destination), '--case', name]
    code = subprocess.call(command, cwd=ROOT, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
    if code: return code
    progress = json.loads((root / 'progress.json').read_text(encoding='utf-8'))
    with (destination / 'comparison_summary.csv').open(encoding='utf-8-sig', newline='') as f:
        metrics = next(csv.DictReader(f))
    progress.append({'case': name, 'process_exit': code, 'finished': now(), 'R_execution': False, 'metrics': metrics})
    atomic_json(root / 'progress.json', progress)
    protocol = json.loads((root / 'protocol.json').read_text(encoding='utf-8'))
    unchanged = all(hashlib.sha256((ROOT / path).read_bytes()).hexdigest() == checksum for path, checksum in protocol['engine_sha256'].items())
    atomic_json(root / 'completed.json', {'finished': now(), 'case_count': len(progress), 'R_execution': False,
        'engine_unchanged': unchanged, 'results': progress})
    return 0


if __name__ == '__main__': raise SystemExit(main())
