"""Verify the delivered files and run only the 16 logging/resumption tests.

No model fitting, R, CUDA execution or package installation is performed.
"""
import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
import zipfile
from atomic_io import atomic_json
from verify_bundle import verify

ROOT = Path(__file__).resolve().parents[1]
TESTS = ['tests/test_job_logger.py', 'tests/test_replication_atomic_io.py',
         'tests/test_replication_resource_resume.py']


def check_extracted_files(bundle):
    with zipfile.ZipFile(bundle) as archive:
        manifest = json.loads(archive.read('PUBLIC_BUNDLE_MANIFEST.json'))
        for row in manifest['files']:
            path = ROOT / row['path']
            if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != row['sha256']:
                raise ValueError('Extracted file differs from ZIP: ' + row['path'])
        for name in ('START_HERE.md', 'PUBLIC_BUNDLE_MANIFEST.json'):
            if (ROOT / name).read_bytes() != archive.read(name):
                raise ValueError('Extracted metadata differs from ZIP: ' + name)
    return len(manifest['files'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    bundle, out = args.bundle.resolve(), args.out.resolve()
    if out.exists():
        raise ValueError('Use a new output directory; prior evidence is retained')
    out.mkdir(parents=True)
    started = time.perf_counter()
    report = dict(state='running', scope='delivery_only', model_jobs=0, R_jobs=0,
        random_seed=None, random_seed_note='No stochastic fitting',
        software_versions={'python': sys.version}, source_root=str(ROOT))
    atomic_json(out / 'RUN_SUMMARY.json', report)
    error = None
    try:
        report['software_versions']['pytest'] = importlib.metadata.version('pytest')
        report['bundle'] = verify(bundle)
        report['input_checksums'] = report['bundle']['input_checksums']
        report['extracted_files_before'] = check_extracted_files(bundle)
        command = [sys.executable, '-X', 'utf8', '-m', 'pytest', '-q', '-p',
            'no:cacheprovider', '-o', 'addopts=', '--basetemp', str(out / 'pytest_temp'),
            '--junitxml', str(out / 'TEST_RESULTS.xml'), *TESTS]
        env = dict(os.environ, CUDA_VISIBLE_DEVICES='-1', PYTHONDONTWRITEBYTECODE='1',
            PYTEST_DISABLE_PLUGIN_AUTOLOAD='1', PYTHONPATH=str(ROOT / 'src'))
        atomic_json(out / 'COMMAND.json', dict(command=command, cwd=str(ROOT),
            timeout_sec=120, environment={k:env[k] for k in ['CUDA_VISIBLE_DEVICES',
                'PYTHONDONTWRITEBYTECODE','PYTEST_DISABLE_PLUGIN_AUTOLOAD','PYTHONPATH']}))
        with (out / 'stdout.log').open('w', encoding='utf-8') as stdout, \
             (out / 'stderr.log').open('w', encoding='utf-8') as stderr:
            result = subprocess.run(command, cwd=ROOT, env=env, stdout=stdout,
                stderr=stderr, timeout=120, check=False)
        report['exit_code'] = result.returncode
        if result.returncode:
            raise RuntimeError('Related tests failed; inspect retained stdout/stderr')
        suites = ET.parse(out / 'TEST_RESULTS.xml').getroot().iter('testsuite')
        totals = {key:0 for key in ('tests','errors','failures','skipped')}
        for suite in suites:
            for key in totals:
                totals[key] += int(suite.get(key, '0'))
        report['tests'] = totals
        if totals != dict(tests=16, errors=0, failures=0, skipped=0):
            raise RuntimeError('Expected all 16 specified tests, with none skipped')
        report['extracted_files_after'] = check_extracted_files(bundle)
        report['delivered_files_unchanged'] = True
        report['state'] = 'completed'
    except BaseException as exc:
        error = exc
        report.update(state='failed', error=repr(exc))
    finally:
        report['actual_elapsed_sec'] = time.perf_counter() - started
        atomic_json(out / 'RUN_SUMMARY.json', report)
        print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
    if error is not None:
        raise error


if __name__ == '__main__':
    main()
