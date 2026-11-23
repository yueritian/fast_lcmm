"""Verify one owned fresh all-linear fit without optimization or R.

This supplements the independent information auditor: it checks the original
full score and saved posterior/classification consistency, but no Hessian.
Heavy dependencies are imported only when an explicit verification is run.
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
import traceback


ROOT = Path(__file__).resolve().parents[2]
STATE_FILE_LIMIT = 128 * 1024**2
POSTERIOR_TOLERANCE = 1e-8


def digest(path):
    checksum = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024**2), b""):
            checksum.update(block)
    return checksum.hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def finite_json(value):
    if isinstance(value, dict):
        return {str(key): finite_json(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [finite_json(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def write_report(path, report):
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(finite_json(report), stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def verify(case, report, out):
    manifest_path = case / "manifest.json"
    state_path = case / "fitted_result.pt"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
    require(state_path.is_file() and state_path.stat().st_size <= STATE_FILE_LIMIT,
            "Owned fitted state is missing or exceeds validation load budget")
    require(not manifest.get("R_execution", True), "Case records R execution")
    require(manifest.get("minit_cache") is None and manifest.get("initial_state_dir") is None
            and not manifest.get("minit_only", False), "Fresh fit must not reuse saved initial models")
    require(manifest["dtype"] == "float64", "Expected original float64 fit")
    input_path = Path(manifest["input"])
    if not input_path.is_absolute():
        input_path = case / input_path
    input_path = input_path.resolve()
    require(digest(input_path) == manifest["input_sha256"], "Original input SHA256 differs")
    engine = {path.relative_to(ROOT).as_posix(): digest(path)
              for path in sorted((ROOT / "src/fast_lcmm").glob("*.py"))}
    recorded_engine = {key.replace("\\", "/"): value
                       for key, value in manifest.get("engine_sha256", {}).items()}
    require(recorded_engine == engine, "Fresh manifest must bind the unchanged current engine")
    report.update(state_sha256=digest(state_path), manifest_sha256=digest(manifest_path),
                  helper_sha256=digest(__file__), engine_sha256=engine,
                  input_sha256=manifest["input_sha256"], fresh_initialization_controls_checked=True,
                  optimizer_resume_independently_checked=False,
                  scope="Saved-result verification; external optimizer events must separately exclude checkpoint resume.")
    write_report(out, report)

    sys.path.insert(0, str(ROOT / "src"))
    import numpy as np
    import pandas as pd
    import torch
    from fast_lcmm._fit import _score_diagnostics
    from fast_lcmm._multlcmm import _prepare_multivariate
    from fast_lcmm._state import restore_model

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    saved = torch.load(state_path, map_location="cpu", weights_only=False)
    require(getattr(saved, "_model_kind", None) == "multlcmm", "Expected complete multlcmm result")
    require(saved.fixed_formula == manifest["formula"] and saved.random_formula == "~ 1",
            "Saved design differs from original case")
    markers = list(manifest["markers"])
    require(len(markers) >= 2 and len(set(markers)) == len(markers)
            and list(saved.outcomes) == markers and set(manifest["scale"]) == set(markers),
            "Saved marker order or scaling specification differs")
    require(int(saved.ng) == int(manifest["K"]) and int(saved.n_subjects) == int(manifest["subjects"])
            and int(saved.n_obs) == int(manifest["rows"]), "Saved fit dimensions differ")
    divisor = float(manifest["time_divisor"])
    require(math.isfinite(divisor) and divisor > 0, "Invalid original time divisor")
    subject = manifest.get("subject", "ID")
    raw_time = manifest.get("raw_time_col", "Time")
    model_time = manifest.get("model_time_col", "Time01")
    columns = [subject, raw_time, *markers]
    frame = (pd.read_parquet(input_path, columns=columns) if input_path.suffix.lower() == ".parquet"
             else pd.read_csv(input_path, usecols=columns))
    frame = frame.dropna(subset=columns).sort_values([subject, raw_time]).reset_index(drop=True)
    require(len(frame) == int(manifest["rows"])
            and int(frame[subject].nunique()) == int(manifest["subjects"]), "Complete cohort dimensions differ")
    require(np.isfinite(frame[[raw_time, *markers]].to_numpy(dtype=float)).all(),
            "Original time or marker values are nonfinite")
    frame[model_time] = frame[raw_time] / divisor
    for marker in markers:
        scale = manifest["scale"][marker]
        mean, sd = float(scale["mean"]), float(scale["sd"])
        require(math.isfinite(mean) and math.isfinite(sd) and sd > 0, "Invalid original marker scaling")
        require(math.isclose(float(frame[marker].mean()), mean, rel_tol=1e-12, abs_tol=1e-12)
                and math.isclose(float(frame[marker].std(ddof=1)), sd, rel_tol=1e-12, abs_tol=1e-12),
                "Original marker scaling does not reproduce")
        frame[marker] = (frame[marker] - mean) / sd
    global_time_scale = float(frame[model_time].max()) if frame[model_time].max() > 0 else 1.0
    require(float(saved._time_scale) == global_time_scale, "Original global time scale differs")
    require(np.array_equal(np.asarray(saved._y_means), np.zeros(len(markers)))
            and np.array_equal(np.asarray(saved._y_stds), np.ones(len(markers))),
            "Saved result includes an additional outcome standardization")
    model = restore_model(saved, "cpu", torch.float64)
    require(model.q == 1 and model.M == len(markers) and all(name == "linear" for name in model.link_names),
            "Expected all-linear multivariate random-intercept model")
    require(all(bool(torch.isfinite(value).all()) for value in model.state_dict().values()),
            "Saved model state is nonfinite")
    tensors = _prepare_multivariate(frame, manifest["formula"], subject, "~ 1", torch.device("cpu"),
                                   tensor_dtype=torch.float64, standardize_y=False,
                                   time_scale=global_time_scale)
    del frame
    require(tensors["n_fixed"] == model.p and tensors["N"] == int(saved.n_subjects)
            and tensors["N_obs"] == int(saved.n_obs) and tensors["outcomes"] == markers,
            "Reconstructed original design differs")
    call = tuple(tensors[key] for key in ("X", "Z", "Y", "subject_idx", "N"))
    score = _score_diagnostics(model, call)
    ll = float(score["evaluated_loglik"])
    ll_tolerance = max(1e-7, 64 * torch.finfo(torch.float64).eps * abs(ll))
    ll_difference = abs(ll - float(saved.loglik))
    bic = -2 * ll + int(saved.npm) * math.log(tensors["N"])
    bic_difference = abs(bic - float(saved.BIC))
    bic_tolerance = 2 * ll_tolerance + 64 * torch.finfo(torch.float64).eps * abs(bic)
    checks = {"public_conv1": int(saved.conv) == 1,
              "full_score_pass": bool(score["raw_score_satisfied"] and score["max_abs_score"] <= 1e-4),
              "no_numerical_guards": not bool(score["numerical_guard_active"]),
              "saved_loglik_matches": math.isfinite(float(saved.loglik)) and ll_difference <= ll_tolerance,
              "saved_BIC_matches": math.isfinite(float(saved.BIC)) and bic_difference <= bic_tolerance,
              "positive_parameter_count": int(saved.npm) > 0}
    report.update(N=tensors["N"], L=tensors["N_obs"], M=model.M, K=model.K,
                  saved_public_conv=int(saved.conv), score=score, recomputed_loglik=ll,
                  saved_loglik=float(saved.loglik), loglik_difference=ll_difference,
                  loglik_tolerance=ll_tolerance, saved_BIC=float(saved.BIC), recomputed_BIC=bic,
                  BIC_difference=bic_difference, BIC_tolerance=bic_tolerance, npm=int(saved.npm),
                  optimizer_reported_precision_certified=bool(saved.optimization_notes.get("precision_certified", False)),
                  independent_information_checked=False, precision_certified=None, checks=checks)
    write_report(out, report)

    with torch.no_grad():
        posterior = model.posterior_probs(*call).cpu().numpy()
        mixture_proportions = model._class_probs().cpu().numpy()
    ids = pd.Index(tensors["subjects"])
    require(ids.is_unique and not ids.hasnans, "Original subject IDs are not unique/nonmissing")
    require(posterior.shape == (len(ids), model.K) and np.isfinite(posterior).all(),
            "Recomputed posterior shape or finiteness failed")
    assigned = posterior.argmax(axis=1)
    row_sum_error = float(np.max(np.abs(posterior.sum(axis=1) - 1)))
    checks["posterior_valid"] = bool((posterior >= 0).all() and (posterior <= 1 + 1e-10).all()
                                     and row_sum_error <= 1e-10)
    stored_ids = pd.Index(np.asarray(saved.subject_ids))
    require(stored_ids.is_unique and not stored_ids.hasnans and len(stored_ids) == len(ids),
            "Saved assignment subject IDs are not unique/complete")
    assignment_positions = stored_ids.get_indexer(ids)
    require(bool((assignment_positions >= 0).all()), "Saved assignments omit original subject IDs")
    stored_assignments = np.asarray(saved.assigned_class)
    require(stored_assignments.shape == (len(ids),), "Saved assignments have an invalid shape")
    assignment_mismatches = int(np.count_nonzero(stored_assignments[assignment_positions] != assigned))
    require(isinstance(saved.pprob, pd.DataFrame) and "subject_id" in saved.pprob
            and "class" in saved.pprob, "Saved posterior table lacks subject IDs/classes")
    stored_pp = saved.pprob.set_index("subject_id", verify_integrity=True)
    require(not stored_pp.index.hasnans and len(stored_pp) == len(ids), "Saved posterior IDs are not complete")
    posterior_positions = stored_pp.index.get_indexer(ids)
    require(bool((posterior_positions >= 0).all()), "Saved posterior table omits original subject IDs")
    ordered_pp = stored_pp.iloc[posterior_positions]
    probability_columns = [f"prob_class{k + 1}" for k in range(model.K)]
    require(all(name in ordered_pp for name in probability_columns), "Saved class probability columns are incomplete")
    stored_probabilities = ordered_pp[probability_columns].to_numpy(dtype=float)
    require(np.isfinite(stored_probabilities).all(), "Saved posterior probabilities are nonfinite")
    posterior_error = float(np.max(np.abs(stored_probabilities - posterior)))
    stored_row_sum_error = float(np.max(np.abs(stored_probabilities.sum(axis=1) - 1)))
    posterior_class_mismatches = int(np.count_nonzero(ordered_pp["class"].to_numpy() != assigned + 1))
    stored_proportions = np.asarray(saved.proportions, dtype=float)
    require(stored_proportions.shape == (model.K,) and np.isfinite(stored_proportions).all(),
            "Saved mixture proportions have invalid shape/finiteness")
    proportion_error = float(np.max(np.abs(stored_proportions - mixture_proportions)))
    avg_postprob = float(posterior.max(axis=1).mean())
    avg_postprob_error = abs(avg_postprob - float(saved.avg_postprob))
    checks.update(saved_assignments_match=assignment_mismatches == 0,
                  saved_posterior_classes_match=posterior_class_mismatches == 0,
                  saved_posteriors_match=posterior_error <= POSTERIOR_TOLERANCE,
                  saved_posterior_valid=bool((stored_probabilities >= 0).all()
                      and (stored_probabilities <= 1 + 1e-10).all() and stored_row_sum_error <= 1e-10),
                  saved_mixture_proportions_match=proportion_error <= POSTERIOR_TOLERANCE,
                  saved_avg_postprob_matches=math.isfinite(float(saved.avg_postprob))
                      and avg_postprob_error <= POSTERIOR_TOLERANCE)
    report.update(subject_alignment="Unique actual subject IDs; saved assignment and posterior orders aligned independently.",
                  posterior_row_sum_error=row_sum_error, stored_posterior_row_sum_error=stored_row_sum_error,
                  max_saved_posterior_error=posterior_error, posterior_tolerance=POSTERIOR_TOLERANCE,
                  assignment_mismatches=assignment_mismatches, posterior_class_mismatches=posterior_class_mismatches,
                  class_counts=[int(np.count_nonzero(assigned == k)) for k in range(model.K)],
                  mixture_proportions=mixture_proportions.tolist(), posterior_mean_proportions=posterior.mean(axis=0).tolist(),
                  max_saved_mixture_proportion_error=proportion_error, avg_postprob=avg_postprob,
                  saved_avg_postprob_error=avg_postprob_error)
    posterior_path = case / "posteriors.parquet"
    if posterior_path.is_file():
        posterior_digest = digest(posterior_path)
        persisted = pd.read_parquet(posterior_path).set_index("subject_id", verify_integrity=True)
        require(len(persisted) == len(ids) and not persisted.index.hasnans,
                "Persisted posterior artifact IDs are incomplete")
        positions = persisted.index.get_indexer(ids)
        require(bool((positions >= 0).all()) and "class" in persisted
                and all(name in persisted for name in probability_columns),
                "Persisted posterior artifact lacks original subjects/probabilities/classes")
        persisted = persisted.iloc[positions]
        values = persisted[probability_columns].to_numpy(dtype=float)
        artifact_error = float(np.max(np.abs(values - posterior)))
        artifact_class_mismatches = int(np.count_nonzero(persisted["class"].to_numpy() != assigned + 1))
        checks["persisted_posterior_artifact_matches"] = bool(np.isfinite(values).all()
            and artifact_error <= POSTERIOR_TOLERANCE and artifact_class_mismatches == 0)
        require(digest(posterior_path) == posterior_digest, "Persisted posterior artifact changed during verification")
        report.update(persisted_posterior_sha256=posterior_digest,
                      persisted_posterior_max_error=artifact_error,
                      persisted_posterior_class_mismatches=artifact_class_mismatches)
    require(digest(state_path) == report["state_sha256"] and digest(manifest_path) == report["manifest_sha256"]
            and digest(input_path) == report["input_sha256"] and digest(__file__) == report["helper_sha256"]
            and all(digest(ROOT / name) == checksum for name, checksum in engine.items()),
            "Frozen state, source, manifest or input changed during verification")
    checks["frozen_artifacts_unchanged"] = True
    report.update(checks=checks, verified=all(checks.values()), verification_completed=True,
                  failed_checks=[name for name, passed in checks.items() if not passed])
    write_report(out, report)
    require(report["verified"], "Saved result verification failed: " + ", ".join(report["failed_checks"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", required=True)
    parser.add_argument("--out", required=True, help="New JSON report filename")
    args = parser.parse_args()
    case, out = Path(args.case).resolve(), Path(args.out).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    # Reserve a new report without overwriting a prior verification artifact.
    with out.open("x", encoding="utf-8") as stream:
        stream.write("{}\n")
    started = time.perf_counter()
    report = {"case": str(case), "device": "cpu", "dtype": "float64", "threads": 1,
              "verified": False, "verification_completed": False,
              "optimization_executed": False, "R_execution": False,
              "independent_information_checked": False, "precision_certified": None,
              "interpretation": "Full-score/posterior validation supplements, and never replaces, an independent raw-information audit."}
    write_report(out, report)
    try:
        verify(case, report, out)
    except Exception:
        report.update(verified=False, error=traceback.format_exc(), elapsed_sec=time.perf_counter() - started)
        write_report(out, report)
        raise
    report["elapsed_sec"] = time.perf_counter() - started
    write_report(out, report)
    print(json.dumps({"verified": report["verified"], "K": report["K"],
                      "max_abs_score": report["score"]["max_abs_score"],
                      "class_counts": report["class_counts"], "report": str(out)}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
