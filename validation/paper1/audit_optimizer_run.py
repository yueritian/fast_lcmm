"""Run a Python validation driver with durable optimizer checkpoints, never R."""
from __future__ import annotations

import argparse
import datetime
import hashlib
import importlib
import io
import json
import os
from pathlib import Path
import runpy
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))


def _hash_driver_inputs(arguments):
    """Bind direct inputs and manifest preprocessing plus its referenced data."""
    hashes = {}
    for i, key in enumerate(arguments[:-1]):
        if key not in {'--input', '--data', '--manifest', '--start-result'}:
            continue
        path = Path(arguments[i+1])
        payload = path.read_bytes()
        hashes[key] = hashlib.sha256(payload).hexdigest()
        if key == '--manifest':
            manifest = json.loads(payload.decode('utf-8-sig'))
            if not isinstance(manifest, dict) or not isinstance(manifest.get('input'), str):
                raise ValueError('A fitting manifest must name its input file')
            hashes['--manifest:input'] = hashlib.sha256(Path(manifest['input']).read_bytes()).hexdigest()
    return hashes


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--events", required=True)
    parser.add_argument("--resume-checkpoints")
    parser.add_argument("--source-root", help="Frozen engine root containing src/fast_lcmm")
    parser.add_argument("script")
    parser.add_argument("arguments", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    engine_root = Path(args.source_root).resolve() if args.source_root else ROOT
    if not (engine_root / 'src/fast_lcmm/__init__.py').is_file():
        raise ValueError('Engine source root must contain src/fast_lcmm')
    sys.path.insert(0, str(engine_root / 'src'))
    script = Path(args.script).resolve()
    if script.suffix.lower() != ".py":
        raise ValueError("Only Python validation drivers are accepted")
    directory = Path(args.events).resolve()
    directory.mkdir(parents=True, exist_ok=False)
    import torch
    module = importlib.import_module("fast_lcmm._multlcmm")
    if Path(module.__file__).resolve() != engine_root / 'src/fast_lcmm/_multlcmm.py':
        raise ValueError('Loaded optimizer does not match the requested source root')
    source = {p.relative_to(engine_root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
              for p in sorted((engine_root / "src/fast_lcmm").glob("*.py"))}
    reusable = {}
    resume_directory = None
    def argument_signature(values):
        # A replay writes into a new output directory, preserving the old run.
        return [v for i, v in enumerate(values)
                if v != '--out' and not (i and values[i-1] == '--out')]
    input_hashes = _hash_driver_inputs(args.arguments)
    if args.resume_checkpoints:
        resume_directory = Path(args.resume_checkpoints).resolve()
        prior = json.loads((resume_directory / 'SOURCE_CONTEXT.json').read_text(encoding='utf-8-sig'))
        if (prior['engine_sha256'] != source or prior['torch'] != torch.__version__
                or Path(prior['script']).resolve() != script
                or argument_signature(prior['arguments']) != argument_signature(args.arguments)):
            raise ValueError('Checkpoint replay requires identical engine, Torch, script and fit controls')
        prior_hashes = prior.get('input_sha256_by_argument')
        if prior_hashes is None:
            # Older fitting drivers already persisted their input digest.
            old_out = Path(prior['arguments'][prior['arguments'].index('--out')+1])
            context = json.loads((old_out/'CONTEXT.json').read_text(encoding='utf-8-sig'))
            prior_hashes = {'--input': context['input_sha256']}
        if not input_hashes or prior_hashes != input_hashes:
            raise ValueError('Checkpoint replay requires unchanged, hashed fitting data')
        if prior.get('script_sha256') != hashlib.sha256(script.read_bytes()).hexdigest():
            raise ValueError('Checkpoint replay requires the same validation driver')
        begins = {}
        last_begin_ordinal = 0
        for line in (resume_directory / 'events.jsonl').read_text(encoding='utf-8-sig').splitlines():
            row = json.loads(line)
            ordinal = row.get('ordinal')
            if row['event'] == 'optimizer_begin':
                begins[ordinal] = row
                last_begin_ordinal = ordinal
            if row['event'] in {'optimizer_finished', 'optimizer_resumed'}:
                if not begins[ordinal].get('checkpoint_sha256') or not row.get('checkpoint_sha256'):
                    raise ValueError('Checkpoint replay requires recorded initial and final checkpoint digests')
                row.setdefault('subtree_last_ordinal', last_begin_ordinal)
                reusable[ordinal] = (begins[ordinal], row)
    counter = 0
    def event(row):
        row["timestamp"] = datetime.datetime.now().astimezone().isoformat()
        with (directory / "events.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row, default=str) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        print(json.dumps(row, default=str), flush=True)
    def persist(model, name, result=None):
        target = directory / (name + ".pt")
        temporary = target.with_suffix(".tmp")
        with temporary.open("wb") as stream:
            torch.save({"K": model.K, "p": model.p, "q": model.q, "M": getattr(model, 'M', 1),
                        "link_names": getattr(model, 'link_names', [getattr(model, 'link_name', 'linear')]),
                        "return_value": result,
                        "cpu_rng": torch.get_rng_state(),
                        "cuda_rng": torch.cuda.get_rng_state_all() if model.beta.is_cuda else None,
                        "requires_grad": {k: p.requires_grad for k, p in model.named_parameters()},
                        "state_dict": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}}, stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, target)
        return hashlib.sha256(target.read_bytes()).hexdigest()

    def verified_payload(path, expected_digest):
        content = path.read_bytes()
        if hashlib.sha256(content).hexdigest() != expected_digest:
            raise ValueError(f'Checkpoint digest mismatch: {path}')
        # Load exactly the bytes checked, rather than re-opening the path.
        return torch.load(io.BytesIO(content), map_location='cpu', weights_only=False)
    def result_detail(result):
        if result is None:
            return {'loglik': None, 'converged': None, 'niter': 0, 'return_kind': 'none'}
        if isinstance(result, dict):
            return {'loglik': result.get('loglik'), 'converged': result.get('converged'),
                    'niter': result.get('iterations', 0), 'return_kind': 'dict'}
        return {'loglik': result[0], 'converged': bool(result[1]), 'niter': result[2],
                'return_kind': 'tuple'}
    def wrap(original, label):
        def logged(model, tensors, *controls, **kwargs):
            nonlocal counter
            counter += 1
            ordinal = counter
            initial_digest = persist(model, f"{ordinal:04d}_{label}_initial")
            event({"event": "optimizer_begin", "ordinal": ordinal, "stage": label,
                   "K": model.K, "controls": controls, "kwargs": kwargs,
                   "checkpoint_sha256": initial_digest})
            begin = time.perf_counter()
            if ordinal in reusable:
                prior_begin, prior_end = reusable[ordinal]
                if (prior_begin['stage'] == label and prior_begin['controls'] == list(controls)
                        and prior_begin['kwargs'] == kwargs and prior_begin['K'] == model.K):
                    initial_path = resume_directory / f'{ordinal:04d}_{label}_initial.pt'
                    final_path = resume_directory / f'{ordinal:04d}_{label}_finished.pt'
                    initial_payload = verified_payload(initial_path, prior_begin['checkpoint_sha256'])
                    initial = initial_payload['state_dict']
                    current = model.state_dict()
                    if (current.keys() == initial.keys() and all(
                            torch.equal(current[k].detach().cpu(), v) for k, v in initial.items())
                            and initial_payload.get('requires_grad', {k: p.requires_grad for k, p in model.named_parameters()})
                                == {k: p.requires_grad for k, p in model.named_parameters()}):
                        final_payload = verified_payload(final_path, prior_end['checkpoint_sha256'])
                        result = final_payload.get('return_value')
                        if result is None and label == 'lbfgs':
                            result = (prior_end['loglik'], prior_end['converged'], prior_end['niter'],
                                      prior_end['diagnostics'].get('error', ''))
                        elif result is None and label == 'beta_precision':
                            result = {'loglik': prior_end['loglik'], 'converged': prior_end['converged'],
                                      'iterations': prior_end['niter'], 'diagnostics': prior_end['diagnostics']}
                        if result is not None or (label == 'linear_precision' and 'return_value' in final_payload):
                            counter = max(counter, prior_end['subtree_last_ordinal'])
                            model.load_state_dict(final_payload['state_dict'])
                            model._optimization_diagnostics = prior_end['diagnostics']
                            if 'cpu_rng' in final_payload: torch.set_rng_state(final_payload['cpu_rng'])
                            if final_payload.get('cuda_rng') is not None:
                                torch.cuda.set_rng_state_all(final_payload['cuda_rng'])
                            final_digest = persist(model, f'{ordinal:04d}_{label}_finished', result)
                            detail = result_detail(result)
                            event({'event': 'optimizer_resumed', 'ordinal': ordinal, 'stage': label,
                                   'K': model.K, **detail, 'diagnostics': model._optimization_diagnostics,
                                   'source_checkpoint': str(final_path),
                                   'source_checkpoint_sha256': prior_end['checkpoint_sha256'],
                                   'checkpoint_sha256': final_digest,
                                   'original_elapsed_sec': prior_end.get('original_elapsed_sec', prior_end['elapsed_sec']),
                                   'subtree_last_ordinal': counter,
                                   'elapsed_sec': time.perf_counter()-begin})
                            return result
            try:
                result = original(model, tensors, *controls, **kwargs)
            except BaseException as error:
                persist(model, f"{ordinal:04d}_{label}_interrupted")
                event({"event": "optimizer_interrupted", "ordinal": ordinal,
                       "stage": label, "K": model.K, "error": repr(error)})
                raise
            final_digest = persist(model, f"{ordinal:04d}_{label}_finished", result)
            detail = result_detail(result)
            event({"event": "optimizer_finished", "ordinal": ordinal, "stage": label,
                   "subtree_last_ordinal": counter,
                   "K": model.K, **detail, "elapsed_sec": time.perf_counter() - begin,
                   "checkpoint_sha256": final_digest,
                   "diagnostics": getattr(model, "_optimization_diagnostics", {})})
            return result
        return logged
    (directory / "SOURCE_CONTEXT.json").write_text(json.dumps(
        {"script": str(script), "arguments": args.arguments, "R_execution": False,
         "python": sys.version, "torch": torch.__version__, "engine_sha256": source,
         "engine_source_root": str(engine_root), "loaded_optimizer_path": str(Path(module.__file__).resolve()),
         "script_sha256": hashlib.sha256(script.read_bytes()).hexdigest(),
         "input_sha256_by_argument": input_hashes,
         "resume_from": str(resume_directory) if resume_directory else None}, indent=2), encoding="utf-8")
    module._fit_one = wrap(module._fit_one, "start")
    module._lbfgs_loop = wrap(module._lbfgs_loop, "lbfgs")
    single_module = importlib.import_module("fast_lcmm._lcmm")
    single_module._fit_one = wrap(single_module._fit_one, "single_start")
    precision_module = importlib.import_module("fast_lcmm._beta_optimizer")
    precision_module.polish_beta_stationarity = wrap(precision_module.polish_beta_stationarity, "beta_precision")
    stationarity_module = importlib.import_module("fast_lcmm._stationarity")
    stationarity_module.polish_linear_stationarity = wrap(
        stationarity_module.polish_linear_stationarity, "linear_precision")
    sys.argv = [str(script), *args.arguments]
    runpy.run_path(str(script), run_name="__main__")


if __name__ == "__main__":
    main()
