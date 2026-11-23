"""Audit four saved endpoints sequentially, preserving every attempt."""
from __future__ import annotations
import argparse
import gc
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'validation'))
sys.path.insert(0, str(Path(__file__).parent))
from run_logged_job import atomic_json, now


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', required=True)
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    from audit_n500_saved_curvature import main as audit
    import psutil
    import torch
    original = ROOT / 'validation/reports/paper1_n500_20261005'
    logged = ROOT / 'validation/reports/paper1_n500_logged_20261005'
    engine = json.loads((original / 'protocol.json').read_text(encoding='utf-8'))['engine_sha256']
    records = []
    for case in ['mult_linear_splines', 'lcmm_linear', 'lcmm_beta', 'lcmm_splines']:
        if psutil.virtual_memory().available < 1.25 * 1024**3:
            atomic_json(out / 'paused_resources.json', {'next_case': case, 'completed': records, 'timestamp': now()})
            return 2
        if case.startswith('mult_'):
            source_case = original / 'cases' / case
            state = original / 'continuation' / case / 'finished.pt'
        else:
            source_case = logged / 'cases' / case
            state = source_case / 'fitted_result_02_K2.pt'
        sys.argv = ['audit_n500_saved_curvature.py', '--case', str(source_case), '--out', str(out / case), '--state', str(state), '--device', args.device]
        print(json.dumps({'case': case, 'event': 'audit_begin', 'timestamp': now()}), flush=True)
        try:
            audit()
            row = json.loads((out / case / 'audit.json').read_text(encoding='utf-8'))
            row['source_state_sha256'] = hashlib.sha256(state.read_bytes()).hexdigest()
        except Exception as exc:
            row = {'case': case, 'error': repr(exc), 'audit_pass': False, 'R_execution': False}
            atomic_json(out / case / 'error.json', row)
        records.append(row)
        atomic_json(out / 'progress.json', records)
        gc.collect()
        if args.device == 'cuda': torch.cuda.empty_cache()
    unchanged = all(hashlib.sha256((ROOT / p).read_bytes()).hexdigest() == checksum for p, checksum in engine.items())
    atomic_json(out / 'completed.json', {'finished': now(), 'records': records,
        'audit_pass_count': sum(r['audit_pass'] for r in records), 'engine_unchanged': unchanged, 'R_execution': False,
        'scope': 'Diagnostic continuation; baseline API convergence flags are preserved'})
    return 0


if __name__ == '__main__': raise SystemExit(main())
