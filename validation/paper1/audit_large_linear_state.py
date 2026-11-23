"""Read-only full-row information audit of one owned all-linear SICdb state.

The case manifest supplies the frozen input, marker standardization and time
divisor. This validation tool never calls an optimizer or a chunked Hessian.
Run it under the external resource logger; its 1B work cap is validation-only.
Heavy dependencies are imported only inside ``audit``.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time


ROOT = Path(__file__).resolve().parents[2]
FREE_LIMIT = 64
VALIDATION_WORK_LIMIT = 1_000_000_000
STATE_FILE_LIMIT = 128 * 1024**2


def digest(path):
    checksum = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024**2), b""):
            checksum.update(block)
    return checksum.hexdigest()


def json_safe(value):
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def atomic_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(json_safe(value), stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def event(out, stage, **fields):
    record = {"stage": stage, **fields}
    with (out / "events.jsonl").open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(json_safe(record), ensure_ascii=False, allow_nan=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    atomic_json(out / "STATUS.json", record)
    print(json.dumps(json_safe(record), ensure_ascii=False, allow_nan=False), flush=True)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify_stage_provenance(payload, case, manifest, K, context):
    """Bind a replayed stage to the immutable original checkpoint and event."""
    require(Path(payload["original_case"]).resolve() == case,
            "Replay state belongs to a different original case")
    require(int(payload["original_case_K"]) == int(manifest["K"]),
            "Replay original case K differs from the manifest")
    phase = payload["source_phase"]
    ordinal = int(payload["source_ordinal"])
    require(phase in ("minit", "mixture") and ordinal >= 1, "Invalid replay stage")
    source = Path(payload["source_path"]).resolve()
    events_path = Path(payload["source_event_path"]).resolve()
    require(source == case / "checkpoints" / f"start_{ordinal:03d}.pt",
            "Replay source is not the recorded original case checkpoint")
    require(events_path == case / "start_events.jsonl",
            "Replay event log is not the original case event log")
    require(digest(source) == payload["source_sha256"], "Original checkpoint SHA256 differs")
    require(digest(events_path) == payload["source_event_sha256"], "Original event log SHA256 differs")
    matches = [record for line in events_path.read_text(encoding="utf-8-sig").splitlines()
               if line.strip() for record in [json.loads(line)]
               if record.get("event") == "start_finished" and record.get("ordinal") == ordinal]
    require(len(matches) == 1 and matches[0] == payload["recorded_event"],
            "Replay source ordinal does not identify the exact recorded event")
    record = matches[0]
    require(record["phase"] == phase and int(record["K"]) == K,
            "Replay tensor K or phase differs from its original event")
    require(K == (1 if phase == "minit" else int(manifest["K"])),
            "Replay stage K does not match its phase")
    context.update(original_checkpoint=str(source), original_checkpoint_sha256=payload["source_sha256"],
                   original_event_log=str(events_path), original_event_log_sha256=payload["source_event_sha256"],
                   source_phase=phase, source_ordinal=ordinal, original_case_K=int(manifest["K"]),
                   replay_provenance_verified=True, fresh_fit=False)


def audit(args, out):
    case = Path(args.case).resolve()
    state_path = Path(args.state).resolve()
    manifest_path = case / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
    require(state_path.is_file(), "Owned state file is missing")
    require(state_path.stat().st_size <= STATE_FILE_LIMIT, "State file exceeds validation load budget")
    input_path = Path(manifest["input"])
    if not input_path.is_absolute():
        input_path = case / input_path
    input_path = input_path.resolve()
    expected_input_hash = manifest["input_sha256"]
    require(digest(input_path) == expected_input_hash, "Input SHA256 differs from case manifest")
    markers = list(manifest["markers"])
    require(len(markers) >= 2 and len(set(markers)) == len(markers), "Invalid multivariate markers")
    require(int(manifest["rows"]) > 0 and int(manifest["subjects"]) > 0, "Invalid dimensions")
    divisor = float(manifest["time_divisor"])
    require(math.isfinite(divisor) and divisor > 0, "Invalid original time divisor")
    require(set(markers) == set(manifest["scale"]), "Marker scaling specification is incomplete")
    for marker in markers:
        scale = manifest["scale"][marker]
        require(math.isfinite(float(scale["mean"]))
                and math.isfinite(float(scale["sd"])) and float(scale["sd"]) > 0,
                "Invalid original marker scaling")
    source_hashes = {str(path.relative_to(ROOT)).replace("\\", "/"): digest(path)
                     for path in [Path(__file__), ROOT / "src/fast_lcmm/_multlcmm.py",
                                  ROOT / "src/fast_lcmm/_link.py", ROOT / "src/fast_lcmm/_fit.py",
                                  ROOT / "src/fast_lcmm/_state.py", ROOT / "src/fast_lcmm/_spec.py"]}
    context = {"case": str(case), "state": str(state_path), "state_sha256": digest(state_path),
               "manifest_sha256": digest(manifest_path), "input_sha256": expected_input_hash,
               "source_sha256": source_hashes, "threads": args.threads, "device": "cpu",
               "dtype": "float64", "R_execution": False, "optimization_executed": False,
               "hessian_method": "original_full_row_functional_hessian",
               "validation_work_limit": VALIDATION_WORK_LIMIT,
               "state_file_limit_bytes": STATE_FILE_LIMIT}
    atomic_json(out / "CONTEXT.json", context)
    event(out, "metadata_verified")

    # Import only after hashes/metadata have been retained. External supervision
    # bounds both deserialization and full-row tensor/autograd allocation.
    sys.path.insert(0, str(ROOT / "src"))
    import numpy as np
    import pandas as pd
    import torch
    from fast_lcmm._fit import _score_diagnostics
    from fast_lcmm._multlcmm import CommonLatentProcessLCMM, _prepare_multivariate
    from fast_lcmm._state import restore_model

    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    event(out, "loading_owned_state")
    loaded = torch.load(state_path, weights_only=False, map_location="cpu")
    time_scale = None
    if isinstance(loaded, dict):
        state = loaded.get("state_dict", loaded)
        require(isinstance(state, dict) and "beta" in state and "log_sigma" in state,
                "Bare state does not contain an all-linear model")
        K, p = state["beta"].shape
        M = state["log_sigma"].numel()
        require(M == len(markers) and state["chol_D"].numel() == 1,
                "State is not a multivariate random-intercept model")
        for key, expected in (("K", K), ("p", p), ("q", 1)):
            require(key not in loaded or int(loaded[key]) == expected,
                    "State dimension metadata differs from its tensors")
        require("input_sha256" not in loaded or loaded["input_sha256"] == expected_input_hash,
                "State and case input hashes differ")
        require("formula" not in loaded or loaded["formula"] == manifest["formula"],
                "State and case formulas differ")
        require("scale" not in loaded or loaded["scale"] == manifest["scale"],
                "State and case marker scaling differ")
        require("time_divisor" not in loaded or float(loaded["time_divisor"]) == divisor,
                "State and case time divisors differ")
        require("markers" not in loaded or loaded["markers"] == markers,
                "State and case marker order differ")
        for key in ("original_case", "source_case"):
            require(key not in loaded or Path(loaded[key]).resolve() == case,
                    "Bare state belongs to another original case")
        if "source_phase" in loaded:
            verify_stage_provenance(loaded, case, manifest, K, context)
        else:
            require(K == int(manifest["K"]), "Unbound bare state K differs from the case K")
            require("source_case" in loaded or state_path.is_relative_to(case),
                    "Bare state needs original case ownership metadata")
        if "time_scale" in loaded:
            time_scale = float(loaded["time_scale"])
        model = CommonLatentProcessLCMM(K, p, 1, M, link_names=["linear"] * M,
            link_kwargs=[{"trainable": True} for _ in markers]).double()
        model.load_state_dict(state, strict=True)
        restoration = "bare_public_all_linear_state"
        template_path = case / "fitted_result.pt"
        if template_path.is_file():
            require(template_path.stat().st_size <= STATE_FILE_LIMIT, "Template exceeds load budget")
            template = torch.load(template_path, weights_only=False, map_location="cpu")
            require(getattr(template, "fixed_formula", None) == manifest["formula"],
                    "Case fitted template has another formula")
            template_time_scale = float(template._time_scale)
            require(time_scale is None or time_scale == template_time_scale,
                    "Bare state time scale differs from original fitted template")
            time_scale = template_time_scale
            context.update(time_scale_template=str(template_path), time_scale_template_sha256=digest(template_path))
            del template
    else:
        require(getattr(loaded, "_model_kind", None) == "multlcmm", "Expected a multlcmm result")
        require(loaded.fixed_formula == manifest["formula"], "Result and case formulas differ")
        model = restore_model(loaded, "cpu", torch.float64)
        time_scale = float(loaded._time_scale)
        K, p, M = model.K, model.p, model.M
        restoration = "complete_fitted_result"
        require(K == int(manifest["K"]), "Result K differs from the requested case K")
        require(state_path.is_relative_to(case), "Complete fitted result must be owned by the original case")
    require(model.q == 1 and model.M == len(markers) and model.M >= 2
            and all(name == "linear" for name in model.link_names),
            "Audit supports only all-linear multivariate q=1 states")
    require(all(bool(torch.isfinite(value).all()) for value in model.state_dict().values()),
            "Owned state contains nonfinite values")
    if time_scale is not None:
        require(math.isfinite(time_scale) and time_scale > 0, "Invalid saved model time scale")

    bases = {name: parameter.detach().clone() for name, parameter in model.named_parameters()}
    specs, pieces, names, size = [], [], [], 0
    for name, parameter in model.named_parameters():
        mask = torch.full(parameter.shape, parameter.requires_grad, dtype=torch.bool)
        if name == "pi_logits":
            mask[-1] = False
        if name == "beta":
            mask[0, 0] = False
        if name == "chol_D":
            mask[:] = False
        indices = mask.reshape(-1).nonzero().reshape(-1)
        if not indices.numel():
            continue
        specs.append((name, indices, size, indices.numel()))
        pieces.append(parameter.detach().reshape(-1)[indices])
        names.extend(f"{name}[{int(index)}]" for index in indices)
        size += indices.numel()
    require(0 < size <= FREE_LIMIT, "Validation free-parameter limit exceeded")
    work = int(manifest["rows"]) * M * size * size
    require(work <= VALIDATION_WORK_LIMIT, "Validation-only full Hessian work budget exceeded")
    context.update(K=K, p=p, q=1, M=M, restoration=restoration, free_parameters=size,
                   raw_curvature_work_estimate=work, saved_model_time_scale=time_scale,
                   state_parameter_dtype=str(model.beta.dtype))
    atomic_json(out / "CONTEXT.json", context)
    event(out, "state_verified", free_parameters=size, raw_curvature_work_estimate=work)

    raw_time = manifest.get("raw_time_col", "Time")
    model_time = manifest.get("model_time_col", "Time01")
    subject = manifest.get("subject", "ID")
    columns = [subject, raw_time, *markers]
    if input_path.suffix.lower() == ".parquet":
        frame = pd.read_parquet(input_path, columns=columns)
    else:
        frame = pd.read_csv(input_path, usecols=columns)
    frame = frame.dropna(subset=columns).sort_values([subject, raw_time]).reset_index(drop=True)
    require(len(frame) == int(manifest["rows"])
            and int(frame[subject].nunique()) == int(manifest["subjects"]),
            "Actual complete input dimensions differ from manifest")
    require(np.isfinite(frame[[raw_time, *markers]].to_numpy(dtype=float)).all(),
            "Input contains nonfinite time or marker values")
    frame[model_time] = frame[raw_time] / divisor
    default_time_scale = float(frame[model_time].max()) if frame[model_time].max() > 0 else 1.0
    require(time_scale is None or time_scale == default_time_scale,
            "Saved time scale differs from the original case preparation")
    for marker in markers:
        scale = manifest["scale"][marker]
        frame[marker] = (frame[marker] - float(scale["mean"])) / float(scale["sd"])
    tensors = _prepare_multivariate(frame, manifest["formula"], subject, "~ 1",
        torch.device("cpu"), tensor_dtype=torch.float64, standardize_y=False, time_scale=time_scale)
    del frame
    require(tensors["n_fixed"] == p and tensors["N_obs"] == int(manifest["rows"])
            and tensors["N"] == int(manifest["subjects"]) and tensors["M"] == M,
            "Prepared model dimensions differ from saved state or manifest")
    require(tensors["outcomes"] == markers, "Formula marker order differs from manifest")
    call = tuple(tensors[key] for key in ("X", "Z", "Y", "subject_idx", "N"))
    event(out, "input_prepared", rows=tensors["N_obs"], subjects=tensors["N"])

    flat = torch.cat(pieces).requires_grad_(True)
    objective_calls = 0
    def objective(values):
        nonlocal objective_calls
        objective_calls += 1
        parameters = dict(bases)
        for name, indices, start, count in specs:
            parameters[name] = bases[name].reshape(-1).scatter(
                0, indices, values[start:start+count]).reshape(bases[name].shape)
        return torch.func.functional_call(model, parameters, call)

    started = time.perf_counter()
    score = _score_diagnostics(model, call)
    value = objective(flat)
    gradient = torch.autograd.grad(value, flat)[0]
    require(bool(torch.isfinite(value)) and bool(torch.isfinite(gradient).all()),
            "Original objective or canonical gradient is nonfinite")
    report = {**context, "score": score, "loglik": -float(value.detach()),
              "canonical_parameter_names": names, "canonical_gradient": gradient.detach().tolist(),
              "canonical_max_abs_score": float(gradient.detach().abs().max()),
              "numerical_guard_reasons": score["numerical_guard_reasons"],
              "audit_completed": False, "precision_certified": False}
    atomic_json(out / "audit.json", report)
    event(out, "full_score_saved", max_abs_score=score["max_abs_score"])
    # Independent original full-row Hessian: no stationarity/chunk helper call.
    event(out, "full_hessian_started", work_estimate=work)
    hessian = torch.autograd.functional.hessian(objective, flat)
    require(bool(torch.isfinite(hessian).all()), "Original full Hessian is nonfinite")
    asymmetry = float((hessian-hessian.T).abs().max())
    symmetric_hessian = (hessian+hessian.T) / 2
    eigenvalues = torch.linalg.eigvalsh(symmetric_hessian)
    cutoff = max(1e-10, float(eigenvalues[-1]) * 1e-12)
    positive = bool(eigenvalues[0] > cutoff)
    require(all(digest(ROOT / path) == checksum for path, checksum in source_hashes.items()),
            "Audit source changed during the independent calculation")
    require(digest(state_path) == context["state_sha256"], "Owned state file changed during audit")
    require(digest(manifest_path) == context["manifest_sha256"], "Case manifest changed during audit")
    require(digest(input_path) == expected_input_hash, "Input changed during audit")
    for path_key, checksum_key in (("original_checkpoint", "original_checkpoint_sha256"),
                                   ("original_event_log", "original_event_log_sha256"),
                                   ("time_scale_template", "time_scale_template_sha256")):
        if path_key in context:
            require(digest(context[path_key]) == context[checksum_key],
                    "Owned provenance or time scale template changed during audit")
    report.update(raw_canonical_hessian=hessian.detach().tolist(),
                  symmetric_canonical_hessian=symmetric_hessian.detach().tolist(), raw_eigenvalues=eigenvalues.tolist(),
                  information_cutoff=cutoff, positive_information=positive,
                  hessian_asymmetry_before_symmetrization=asymmetry,
                  precision_certified=bool(score["score_satisfied"] and positive),
                  audit_completed=True, full_row_hessian_calls=1,
                  objective_calls=objective_calls, elapsed_sec=time.perf_counter()-started)
    atomic_json(out / "audit.json", report)
    event(out, "completed", precision_certified=report["precision_certified"],
          max_abs_score=score["max_abs_score"], min_information_eigenvalue=float(eigenvalues[0]),
          information_cutoff=cutoff, elapsed_sec=report["elapsed_sec"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", required=True, help="Owned case directory containing manifest.json")
    parser.add_argument("--state", required=True, help="Owned bare state or complete fitted_result.pt")
    parser.add_argument("--out", required=True, help="New audit output directory; existing directories are rejected")
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args()
    require(args.threads == 1, "This full-row validation audit is CPU float64 with one thread only")
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=False)
    try:
        audit(args, out)
    except Exception as error:
        event(out, "failed", error=repr(error), R_execution=False, optimization_executed=False)
        raise
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
