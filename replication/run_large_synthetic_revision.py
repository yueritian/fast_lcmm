"""Run the fixed independent public benchmark sequentially; retain all outputs."""
import argparse
from pathlib import Path
import subprocess
import sys
import time
from common import HERE, ROOT, write, fresh_out, finish, engine_hashes, sha, load


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out')
    a = p.parse_args()
    out = fresh_out(a.out, 'large_synthetic_revision')
    started = time.perf_counter()
    before = engine_hashes()
    protocol = dict(N=6000, L=240000, M=4, seed=20261023,
        generated_K=4, follow_up='unequal, initially uniform integers 12\u201373; total fixed',
        clinical_records_used=False, match_SICdb_dimensions=False,
        sequential_K=[1, 2, 3, 4, 5], K1=dict(rep=1, maxiter=80),
        K2_to_K5=dict(rep=20, maxiter=50, search_branches=2),
        device_control=dict(K=2, rep=5, maxiter=50, cpu_threads=16,
            order=['cpu', 'cuda'], identical_saved_initial_vectors=True),
        per_process_timeout_sec=3600, max_process_tree_RSS_GiB=3,
        R_jobs=0, source_sha256=before,
        scripts={n: sha(HERE / n) for n in ('make_large_synthetic_data.py',
            'run_surrogate.py', 'run_public_device.py', 'device_worker.py')})
    write(out / 'PREDECLARED_PROTOCOL.json', protocol)
    phases = [
        ('generation', [HERE / 'make_large_synthetic_data.py', '--out', out / 'input']),
        ('scale', [HERE / 'run_surrogate.py', '--manifest', out / 'input/MANIFEST.json',
            '--out', out / 'scale', '--device', 'cuda', '--timeout-sec', '3600']),
        ('device', [HERE / 'run_public_device.py', '--manifest', out / 'input/MANIFEST.json',
            '--out', out / 'device', '--timeout-sec', '3600']),
    ]
    completed = []
    error = None
    try:
        for name, args in phases:
            write(out / 'STATUS.json', dict(active_phase=name, completed=completed,
                elapsed_sec=time.perf_counter() - started))
            t = time.perf_counter()
            with (out / (name + '.log')).open('w', encoding='utf-8') as log:
                proc = subprocess.run([sys.executable, '-X', 'utf8', '-u',
                    *map(str, args)], cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                    creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
            completed.append(dict(phase=name, exit_code=proc.returncode,
                elapsed_sec=time.perf_counter() - t))
            write(out / 'STATUS.json', dict(active_phase=None, completed=completed,
                elapsed_sec=time.perf_counter() - started))
            if proc.returncode:
                raise RuntimeError(name + ' failed; all completed results and logs retained')
    except BaseException as exc:
        error = repr(exc)
        raise
    finally:
        manifest = out / 'input/MANIFEST.json'
        finish(out, started, state='failed' if error else 'completed', error=error,
            phases=completed, random_seed=protocol['seed'],
            input_sha256=load(manifest)['input_sha256'] if manifest.exists() else None,
            model_source_unchanged=before == engine_hashes(), R_jobs=0)


if __name__ == '__main__':
    main()
