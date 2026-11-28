"""Bounded tests and saved-model SE regressions; never optimize parameters."""
from pathlib import Path
import argparse
import hashlib
import importlib.util
import json
import os
import pickle
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'src'))
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
for name in ['OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS']:
    os.environ[name] = '1'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, value):
    temporary = path.with_suffix(path.suffix+'.partial')
    with temporary.open('w', encoding='utf-8') as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.flush(); os.fsync(stream.fileno())
    os.replace(temporary, path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=['tests', 'saved'], required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--manifest', type=Path)
    parser.add_argument('--before-source', type=Path)
    parser.add_argument('--case')
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    os.chdir(ROOT)
    started = time.perf_counter()
    import numpy as np
    import pandas as pd
    import torch
    torch.set_num_threads(1); torch.set_num_interop_threads(1)
    import fast_lcmm._multlcmm as fitting
    def forbidden(*unused, **kwargs):
        raise AssertionError('SE review must never fit or optimize a model')
    fitting._fit_one = forbidden
    torch.optim.LBFGS.step = forbidden
    torch.optim.Adam.step = forbidden
    baseline = json.loads((ROOT/'replication/CURRENT_RELEASE_SOURCE.json').read_text('utf-8'))
    for path, digest in baseline['engine_sha256'].items():
        assert sha(ROOT/path) == digest, path
    context = dict(python=sys.version, torch=torch.__version__, numpy=np.__version__,
                   pandas=pd.__version__, source_sha256=sha(ROOT/'src/fast_lcmm/inference_mult.py'),
                   engine_modules_unchanged=len(baseline['engine_sha256']),
                   model_fits=0, optimizer_calls=0, random_seed='not used: deterministic derivative checks')
    save(args.out/'CONTEXT.json', context)
    if args.mode == 'tests':
        import pytest
        code = pytest.main(['tests/test_inference_mult.py', 'tests/test_public_api.py',
                            '-q', '--junitxml='+str(args.out/'tests.xml')])
        save(args.out/'RESULT.json', dict(exit_code=int(code), elapsed_sec=time.perf_counter()-started))
        raise SystemExit(code)
    assert args.manifest and args.before_source and args.case
    case = next(x for x in json.loads(args.manifest.read_text('utf-8')) if x['id'] == args.case)
    model_path, input_path = ROOT/case['model'], ROOT/case['input']
    context.update(model_sha256=sha(model_path), input_sha256=sha(input_path), case=case['id'])
    save(args.out/'CONTEXT.json', context)
    fitted = torch.load(model_path, map_location='cpu', weights_only=False)
    before_object = pickle.dumps(fitted, protocol=5)
    data = pd.read_csv(input_path)
    module_name = 'fast_lcmm._review_before_inference'
    module_spec = importlib.util.spec_from_file_location(module_name, args.before_source)
    previous = importlib.util.module_from_spec(module_spec)
    sys.modules[module_name] = previous
    module_spec.loader.exec_module(previous)
    from fast_lcmm.inference_mult import infer
    def progress(event):
        with (args.out/'progress.jsonl').open('a', encoding='utf-8') as stream:
            stream.write(json.dumps(dict(elapsed_sec=time.perf_counter()-started, **event))+'\n')
            stream.flush(); os.fsync(stream.fileno())
        print(json.dumps(event), flush=True)
    options = dict(subject='ID', chunk_units=case.get('chunk_units'), progress=progress, timeout_sec=120)
    old = previous.infer(fitted, data, **options)
    answer = infer(fitted, data, **options)
    assert old.status == 'ok' and answer.status == case['expected_status'], answer.diagnostics
    exact = {}
    for name in ['raw_values', 'estimates', 'information', 'estimated_covariance',
                 'reported_covariance', 'derived_values', 'derived_covariance']:
        exact[name] = bool(np.array_equal(getattr(old, name), getattr(answer, name)))
        assert exact[name], name
    stored = json.loads((ROOT/'replication_results/inference_20261125/verification_final'/case['id']/'INFERENCE.json').read_text())
    for name, field in [('raw_values','estimated_values'), ('estimated_covariance','estimated_covariance'),
                        ('reported_covariance','reported_covariance'), ('derived_covariance','derived_covariance')]:
        np.testing.assert_array_equal(getattr(answer, name), np.asarray(stored[field]))
    save(args.out/'INFERENCE.json', answer.to_json())
    table = answer.coef_table()
    table.to_csv(args.out/'coefficients.csv', index=False)
    weak = answer.status == 'ok_weak_information'
    if weak:
        try:
            answer.vcov()
        except ValueError:
            blocked = True
        else:
            raise AssertionError('Weak information bypassed default access protection')
        assert (table['interval'] == 'uninformative').any()
    else:
        blocked = False
    np.testing.assert_array_equal(answer.vcov(allow_weak=weak), old.vcov())
    chunks = None
    if case['id'] in {'final_spline50', 'final_beta60'}:
        whole = infer(fitted, data, subject='ID', progress=progress, timeout_sec=120)
        assert whole.status == answer.status == 'ok'
        herror = float(np.linalg.norm(whole.information-answer.information)/np.linalg.norm(whole.information))
        verror = float(np.linalg.norm(whole.vcov()-answer.vcov())/np.linalg.norm(whole.vcov()))
        np.testing.assert_allclose(whole.information, answer.information, rtol=1e-9, atol=1e-9)
        np.testing.assert_allclose(whole.vcov(), answer.vcov(), rtol=1e-9, atol=1e-9)
        chunks = dict(full_batches=whole.diagnostics['completed_batches'],
                      chunk_batches=answer.diagnostics['completed_batches'],
                      information_norm_relative_difference=herror, covariance_norm_relative_difference=verror)
    assert before_object == pickle.dumps(fitted, protocol=5)
    assert sha(model_path) == context['model_sha256'] and sha(input_path) == context['input_sha256']
    result = dict(case=case['id'], status=answer.status, bitwise_equal=exact,
                  equals_original_saved_evidence=True, weak_covariance_blocked_by_default=blocked,
                  chunk_comparison=chunks, model_and_input_unchanged=True, model_fits=0, optimizer_calls=0,
                  newton_decrement_squared=answer.diagnostics['newton_decrement_squared'],
                  elapsed_sec=time.perf_counter()-started)
    save(args.out/'RESULT.json', result)
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
