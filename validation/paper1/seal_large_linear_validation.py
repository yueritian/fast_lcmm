"""Seal large-input continuations and fresh-fit evidence without loading models.

Raw information, posterior and fit checks must already exist. This reporter
never fits, differentiates, imports Torch, runs R or modifies manuscript files.
Locally owned posterior tables are read solely for ID-aligned historical ARI.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import re
import time
import traceback

from run_logged_job import atomic_json, now


ROOT = Path(__file__).resolve().parents[2]
CONTROL_KEYS = ("K", "rep", "maxiter", "minit_maxiter", "seed", "device", "dtype",
                "start_strategies", "formula", "markers", "scale", "time_divisor")


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def sha(path):
    checksum = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024**2), b""):
            checksum.update(block)
    return checksum.hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def normalize(hashes):
    return {name.replace("\\", "/"): checksum for name, checksum in hashes.items()}


def job(directory, name):
    path = directory / "jobs" / name
    status = read(path / "status.json")
    require(status["state"] == "completed" and status["exit_code"] == 0
            and not status.get("r_enabled", False) and status.get("stop_reason") is None,
            f"Required job did not complete successfully: {name}")
    require(status.get("monitoring") and status.get("resource_samples", 0) > 0
            and status.get("peak_rss_bytes", 0) > 0, f"Missing resource monitoring: {name}")
    evidence = {filename: sha(path / filename)
                for filename in ("status.json", "stdout.log", "stderr.log", "resources.jsonl")}
    return {"name": name, "directory": str(path), "status": status, "evidence_sha256": evidence}


def information(audit, state, case, frozen):
    require(audit["audit_completed"] and not audit["optimization_executed"]
            and not audit["R_execution"] and audit["device"] == "cpu"
            and audit["dtype"] == "float64" and audit["threads"] == 1
            and audit["hessian_method"] == "original_full_row_functional_hessian",
            "Information must be an independent completed original full-row audit")
    require(Path(audit["state"]).resolve() == state and sha(state) == audit["state_sha256"]
            and Path(audit["case"]).resolve() == case
            and sha(case / "manifest.json") == audit["manifest_sha256"], "Information state/case binding differs")
    for path, checksum in normalize(audit["source_sha256"]).items():
        require(sha(ROOT / path) == checksum
                and checksum == (frozen["engine_sha256"] | frozen["helper_sha256"])[path],
                "Independent audit source differs from final frozen source")
    values = audit["raw_eigenvalues"]
    require(values and all(math.isfinite(value) for value in values), "Invalid raw information spectrum")
    cutoff = max(1e-10, max(values) * 1e-12)
    positive = min(values) > cutoff
    score = audit["score"]
    certified = bool(score["score_satisfied"] and score["raw_score_satisfied"]
                     and score["max_abs_score"] <= 1e-4 and not score["numerical_guard_active"] and positive)
    require(math.isclose(audit["information_cutoff"], cutoff, rel_tol=1e-12, abs_tol=1e-20)
            and audit["positive_information"] == positive and audit["precision_certified"] == certified,
            "Original information or full-score criterion was changed")
    return {"full_score": score["max_abs_score"], "minimum_information_eigenvalue": min(values),
            "information_cutoff": cutoff, "independently_reproduced_precision": certified}


def freeze(directory):
    manifest = read(directory / "SOURCE_MANIFEST.json")
    for section in ("engine_sha256", "helper_sha256", "tests_sha256", "manuscript_sha256"):
        manifest[section] = normalize(manifest[section])
        require(manifest[section], f"Missing frozen section: {section}")
        for path, checksum in manifest[section].items():
            require(sha(ROOT / path) == checksum, f"Current frozen file changed: {path}")
            if section != "manuscript_sha256":
                require(sha(directory / "SOURCE_SNAPSHOT" / path) == checksum,
                        f"Source snapshot does not match: {path}")
    baseline = read(directory / "BASELINE_MANIFEST.json")
    require(normalize(baseline["manuscript_sha256"]) == manifest["manuscript_sha256"],
            "Manuscript files changed since this repair began")
    require(all(checksum == manifest["engine_sha256"][path]
                for path, checksum in normalize(baseline["engine_sha256"]).items()
                if path != "src/fast_lcmm/_stationarity.py"), "Unrelated production source changed")
    mandatory = ("replay_large_linear_precision.py", "audit_optimizer_run.py", "run_sicdb_case.py",
                 "verify_full_linear_result.py", "audit_large_linear_state.py", Path(__file__).name)
    require(all("validation/paper1/" + name in manifest["helper_sha256"] for name in mandatory),
            "The complete validation helper chain must be frozen")
    return manifest, baseline


def replay(directory, K, historical, frozen):
    case = directory / "replays" / f"K{K}"
    before, after, audit = read(case / "BEFORE.json"), read(case / "AFTER.json"), read(case / "curvature/audit.json")
    ordinal, phase = (1, "minit") if K == 1 else (11, "mixture")
    original = historical / "checkpoints" / f"start_{ordinal:03d}.pt"
    require(before["K"] == K and before["source_ordinal"] == ordinal and before["source_phase"] == phase
            and Path(before["source"]).resolve() == original and Path(before["case"]).resolve() == historical
            and sha(original) == before["source_sha256"]
            and sha(historical / "manifest.json") == before["manifest_sha256"]
            and sha(historical / "start_events.jsonl") == before["events_sha256"],
            "Continuation is not the specified owned original stage")
    require(before["engine_sha256"] == frozen["engine_sha256"]
            and before["helper_sha256"] == frozen["helper_sha256"]["validation/paper1/replay_large_linear_precision.py"],
            "Continuation engine/helper differs from frozen source")
    require(before["N"] == 6017 and before["L"] == 237249 and before["M"] == 4
            and before["score"]["max_abs_score"] > 1e-4 and not before["score"]["raw_score_satisfied"]
            and before["binary_state_matches_owned_checkpoint"] and not before["fresh_fit"]
            and not before["truth_used"] and not before["R_used"], "Continuation entry no longer exercises the repair")
    require(sha(case / "before_state.pt") == before["state_sha256"]
            and sha(case / "after_state.pt") == after["state_sha256"] and after["source_unchanged"]
            and after["fixed_coordinates_unchanged"] and not after["errors"]
            and after["engine_sha256_after"] == frozen["engine_sha256"]
            and not after["fresh_fit"] and not after["R_used"]
            and after["return_kind"] == "precision_result" and after["precision_reported_converged"],
            "Continuation did not retain an independently checkable precision result")
    metrics = information(audit, (case / "after_state.pt").resolve(), historical, frozen)
    require(audit.get("replay_provenance_verified") and audit["source_ordinal"] == ordinal
            and audit["source_phase"] == phase and audit["K"] == K
            and metrics["independently_reproduced_precision"], "Independent continuation certificate failed")
    require(abs(audit["score"]["evaluated_loglik"] - after["score"]["evaluated_loglik"]) <= 1e-7
            and abs(metrics["full_score"] - after["score"]["max_abs_score"]) <= 1e-7,
            "Continuation CPU/CUDA retained-point likelihood/score differ")
    diag = after["precision_return"]["diagnostics"]
    logged = [job(directory, f"replay_K{K}"), job(directory, f"replay_K{K}_curvature")]
    return {"kind": "owned_stage_continuation", "K": K, "N": before["N"], "L": before["L"], "M": before["M"],
            "fresh_fit": False, "public_conv": None, "optimizer_precision_reported": after["precision_reported_converged"],
            "before_full_score": before["score"]["max_abs_score"], "before_loglik": before["score"]["evaluated_loglik"],
            "new_loglik": after["score"]["evaluated_loglik"], **metrics, "precision_diagnostics": diag,
            "precision_seconds": after["precision_elapsed_sec"], "jobs": logged,
            "artifact_sha256": {name: sha(case / name) for name in
                ("CONTEXT.json", "BEFORE.json", "AFTER.json", "before_state.pt", "after_state.pt", "curvature/audit.json")},
            "status": "verified"}


def check_optimizer_events(directory, case, K, frozen, manifest):
    path = directory / "checkpoints" / f"full_K{K}"
    context = read(path / "SOURCE_CONTEXT.json")
    arguments = context["arguments"]
    require(not context["R_execution"] and context["resume_from"] is None
            and context["engine_sha256"] == frozen["engine_sha256"]
            and context["script_sha256"] == frozen["helper_sha256"]["validation/paper1/run_sicdb_case.py"]
            and Path(context["script"]).resolve() == ROOT / "validation/paper1/run_sicdb_case.py"
            and context["input_sha256_by_argument"]["--input"] == manifest["input_sha256"]
            and Path(arguments[arguments.index("--out") + 1]).resolve() == case,
            "Fresh optimizer wrapper is not bound to this new fit")
    require(not any(option in arguments for option in
                    ("--resume-checkpoints", "--minit-cache", "--initial-state-dir")), "Fresh fit used replay/cached controls")
    events = [json.loads(line) for line in (path / "events.jsonl").read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    require(not any(event["event"] in ("optimizer_resumed", "optimizer_interrupted") for event in events),
            "Fresh optimizer events contain replay or interruption")
    begins, finishes = {}, {}
    for event in events:
        target = begins if event["event"] == "optimizer_begin" else finishes
        require(event["event"] in ("optimizer_begin", "optimizer_finished") and event["ordinal"] not in target,
                "Unexpected or duplicated optimizer event")
        target[event["ordinal"]] = event
        suffix = "initial" if target is begins else "finished"
        checkpoint = path / f"{event['ordinal']:04d}_{event['stage']}_{suffix}.pt"
        require(sha(checkpoint) == event["checkpoint_sha256"], "Optimizer checkpoint digest changed")
    require(begins.keys() == finishes.keys() and begins, "Incomplete fresh optimizer stage ledger")
    ordinary = [json.loads(line) for line in (case / "start_events.jsonl").read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    require([e["ordinal"] for e in ordinary] == list(range(1, manifest["rep"] + 2))
            and all(e["event"] == "start_finished" and e["K"] == (1 if i == 0 else K)
                    and e["phase"] == ("minit" if i == 0 else "mixture") for i, e in enumerate(ordinary)),
            "Fresh ordinary-start count/phase protocol differs")
    return {"optimizer_stage_count": len(begins), "ordinary_starts": len(ordinary), "resume_used": False,
            "context_sha256": sha(path / "SOURCE_CONTEXT.json"), "events_sha256": sha(path / "events.jsonl")}


def historical_ari(fresh, historical, expected_digest):
    import pandas as pd
    require(sha(fresh) == expected_digest, "Fresh posterior artifact changed since independent verification")
    digests = {"fresh": sha(fresh), "historical": sha(historical)}
    first = pd.read_parquet(fresh, columns=["subject_id", "class"]).set_index("subject_id", verify_integrity=True)
    second = pd.read_parquet(historical, columns=["subject_id", "class"]).set_index("subject_id", verify_integrity=True)
    require(len(first) == len(second) == 6017 and not first.index.hasnans and not second.index.hasnans,
            "Historical classification IDs are missing/duplicated")
    positions = second.index.get_indexer(first.index)
    require(bool((positions >= 0).all()), "Historical classification subject ID set differs")
    a, b = first["class"].tolist(), second.iloc[positions]["class"].tolist()
    choose = lambda n: n * (n - 1) / 2
    pairs = choose(len(a))
    sa, sb = sum(map(choose, Counter(a).values())), sum(map(choose, Counter(b).values()))
    both = sum(map(choose, Counter(zip(a, b)).values()))
    expected = sa * sb / pairs
    denominator = (sa + sb) / 2 - expected
    agreement = (both - expected) / denominator if denominator else 1.0
    require(sha(fresh) == digests["fresh"] and sha(historical) == digests["historical"], "Posterior comparison files changed")
    return agreement, digests


def fresh(directory, K, historical, frozen):
    case = (directory / "fresh" / f"full_K{K}").resolve()
    manifest, summary, verified = read(case / "manifest.json"), read(case / "summary.json"), read(case / "VERIFIED.json")
    prior, prior_summary = read(historical / "manifest.json"), read(historical / "summary.json")
    require(all(manifest[key] == prior[key] for key in CONTROL_KEYS)
            and manifest["subjects"] == prior["subjects"] == 6017
            and manifest["rows"] == prior["rows"] == 237249 and len(manifest["markers"]) == 4
            and manifest["input_sha256"] == prior["input_sha256"] == sha(Path(manifest["input"]))
            and normalize(manifest["engine_sha256"]) == frozen["engine_sha256"]
            and manifest["source_file_sha256"] == frozen["helper_sha256"]["validation/paper1/run_sicdb_case.py"],
            "Fresh fit changed original data, preprocessing, controls or source")
    require(manifest.get("minit_cache") is None and manifest.get("initial_state_dir") is None
            and not manifest.get("minit_only") and not manifest["R_execution"] and not summary["R_execution"],
            "Fresh fit contains a forbidden cache/replay/R substitution")
    state = (case / "fitted_result.pt").resolve()
    require(verified["verified"] and verified["verification_completed"] and all(verified["checks"].values())
            and verified["state_sha256"] == sha(state)
            and verified["manifest_sha256"] == sha(case / "manifest.json")
            and verified["engine_sha256"] == frozen["engine_sha256"]
            and verified["helper_sha256"] == frozen["helper_sha256"]["validation/paper1/verify_full_linear_result.py"]
            and verified["input_sha256"] == manifest["input_sha256"]
            and verified["N"] == 6017 and verified["L"] == 237249 and verified["M"] == 4 and verified["K"] == K
            and verified["saved_public_conv"] == summary["conv"] == 1,
            "Saved public result failed its independent full-score/posterior verification")
    require(abs(verified["saved_loglik"] - summary["loglik"]) <= verified["loglik_tolerance"]
            and abs(verified["saved_BIC"] - summary["BIC"]) <= verified["BIC_tolerance"]
            and verified["class_counts"] == summary["class_counts"], "Saved summary differs from verified model")
    notes = summary["optimization_notes"]
    minit = read(case / "minit_summary.json")
    require(minit["conv"] == 1 and notes["initialization_model_converged"]
            and abs(minit["loglik"] - notes["initialization_model_loglik"]) <= verified["loglik_tolerance"],
            "Fresh K1 initialization did not independently converge within its public fit")
    ledger = check_optimizer_events(directory, case, K, frozen, manifest)
    audit = read(case / "curvature/audit.json")
    metrics = information(audit, state, case, frozen)
    require(audit["K"] == K and audit["M"] == 4 and audit["input_sha256"] == manifest["input_sha256"]
            and metrics["independently_reproduced_precision"]
            and abs(audit["score"]["evaluated_loglik"] - verified["recomputed_loglik"]) <= verified["loglik_tolerance"]
            and abs(metrics["full_score"] - verified["score"]["max_abs_score"]) <= 1e-7,
            "Independent retained-point original information certificate failed")
    public_precision = bool(verified["optimizer_reported_precision_certified"])
    require(public_precision == bool(notes.get("precision_certified", False)), "Precision self-report differs")
    agreement, posterior_hashes = historical_ari(case / "posteriors.parquet", historical / "posteriors.parquet",
                                                verified["persisted_posterior_sha256"])
    logged = [job(directory, f"full_K{K}"), job(directory, f"full_K{K}_verify"), job(directory, f"full_K{K}_curvature")]
    require(not any(option in logged[0]["status"]["command"] for option in
                    ("--resume-checkpoints", "--minit-cache", "--initial-state-dir")), "Fresh job command contains replay")
    with (case / "rep_diagnostics.csv").open(encoding="utf-8-sig", newline="") as stream:
        precision_rows = [{key: value for key, value in row.items() if key.startswith("precision_")}
                          for row in csv.DictReader(stream) if row.get("precision_information_method")]
    return {"kind": "fresh_normal_API_fit", "K": K, "N": verified["N"], "L": verified["L"], "M": verified["M"],
            "fresh_fit": True, "public_conv": summary["conv"], "optimizer_precision_reported": public_precision,
            **metrics, "new_loglik": summary["loglik"], "new_BIC": summary["BIC"],
            "historical_loglik": prior_summary["loglik"], "historical_BIC": prior_summary["BIC"],
            "BIC_difference": summary["BIC"] - prior_summary["BIC"],
            "BIC_worse_beyond_rounding": summary["BIC"] > prior_summary["BIC"] + verified["BIC_tolerance"],
            "historical_class_ARI": agreement, "class_counts": verified["class_counts"],
            "mixture_proportions": verified["mixture_proportions"], "posterior_mean_proportions": verified["posterior_mean_proportions"],
            "class_warning_codes": notes.get("warning_codes", []),
            "class_support_satisfied": notes.get("class_support_satisfied"),
            "fit_seconds": summary["elapsed_sec"], "historical_fit_seconds": prior_summary["elapsed_sec"],
            "mixture_seconds": summary["mixture_elapsed_sec"], "fresh_minit_conv": minit["conv"],
            "logged_seconds": logged[0]["status"]["elapsed_sec"], "peak_RSS_bytes": logged[0]["status"]["peak_rss_bytes"],
            "GPU_peak_allocated_bytes": summary["gpu_peak_allocated_bytes"],
            "GPU_peak_reserved_bytes": summary["gpu_peak_reserved_bytes"], "jobs": logged,
            "optimizer_ledger": ledger, "precision_stage_diagnostics": precision_rows,
            "posterior_comparison_sha256": posterior_hashes,
            "historical_case": str(historical), "historical_manifest_sha256": sha(historical / "manifest.json"),
            "historical_summary_sha256": sha(historical / "summary.json"),
            "artifact_sha256": {name: sha(case / name) for name in
                ("manifest.json", "summary.json", "fitted_result.pt", "minit_result.pt", "minit_summary.json",
                 "VERIFIED.json", "curvature/audit.json", "start_events.jsonl", "rep_diagnostics.csv", "posteriors.parquet")},
            "status": "verified"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, help="Owned resolution directory")
    parser.add_argument("--audit-root", default=str(ROOT / "validation/reports/linear_curvature_audit_20261011_141800"))
    args = parser.parse_args()
    directory, audit_root = Path(args.root).resolve(), Path(args.audit_root).resolve()
    require(directory.is_dir(), "Resolution directory must already exist")
    output, table_path = directory / "OPTIMIZATION_REPORT.json", directory / "COMPARISON_TABLE.csv"
    require(not output.exists() and not table_path.exists(), "Preserve existing sealed reports; use a new report directory")
    started = time.perf_counter()
    cases, errors, tests, reviews = [], [], {}, {}
    report = {"created": now(), "status": "incomplete", "scope": "Two owned-stage continuations and four independent fresh full-hourly API fits.",
              "R_used": False, "model_states_loaded_by_reporter": False,
              "manuscripts_unchanged": False, "fresh_fits_required": 4, "replays_required": 2}
    try:
        frozen, baseline = freeze(directory)
        report.update(source_manifest=frozen, source_manifest_sha256=sha(directory / "SOURCE_MANIFEST.json"),
                      baseline_manifest_sha256=sha(directory / "BASELINE_MANIFEST.json"), manuscripts_unchanged=True,
                      plan=read(directory / "PLAN.json"), plan_sha256=sha(directory / "PLAN.json"))
        scope = read(audit_root / "LARGE_SCOPE_AUDIT.json")
        historical = {item["K"]: Path(item["metadata_sources"][0]).resolve().parent
                      for item in scope["sicdb_full_hourly_cases"]}
        require(set(historical) == {2, 3, 4, 5}, "Original complete full-hourly comparison grid is required")
        for name in ("new_targeted", "final_full_tests"):
            evidence = job(directory, name)
            text = (Path(evidence["directory"]) / "stdout.log").read_text(encoding="utf-8-sig")
            counts = re.findall(r"\b(\d+) passed\b", text)
            require(counts and int(counts[-1]) > 0, f"Passing pytest summary missing: {name}")
            tests[name] = {**evidence, "passed_tests": int(counts[-1])}
        for path in sorted(directory.glob("LARGE_*_REVIEW.json")):
            review = read(path)
            reviewed = review.get("comparison", {}).get("reviewed_sha256", review.get("reviewed_source_sha256"))
            require(reviewed is None or reviewed == frozen["engine_sha256"]["src/fast_lcmm/_stationarity.py"],
                    "Review refers to a different production source")
            findings = review.get("findings", [])
            require(not any(str(item.get("status", "")).lower() in ("open", "unresolved", "pending_fix")
                            for item in findings if isinstance(item, dict)), "Review has unresolved source findings")
            require(not review.get("open_actionable_findings", []), "Standards review has unresolved findings")
            if "test_file_sha256" in review:
                require(frozen["tests_sha256"][review["test_file"]] == review["test_file_sha256"],
                        "Standards review refers to different tests")
            reviews[path.name] = {"path": str(path), "sha256": sha(path), "verdict": review.get("verdict")}
        require("LARGE_SPEC_REVIEW.json" in reviews and "LARGE_STANDARDS_REVIEW.json" in reviews,
                "Both specification and standards reviews are required")
        small_path = Path(baseline["small_matrix_report"]).resolve()
        small = read(small_path)
        report["earlier_small_matrix"] = {"path": str(small_path), "sha256": sha(small_path),
            "stationarity_sha256": small["engine_sha256"]["src/fast_lcmm/_stationarity.py"],
            "same_source_as_large_repair": small["engine_sha256"] == frozen["engine_sha256"],
            "interpretation": "Earlier thirty fits used the pre-chunk source. New targeted tests check preservation of the direct small-data path; this is not a thirty-case rerun on the new source."}
        for kind, K in [("replay", 1), ("replay", 2), *(('fresh', K) for K in (2, 3, 4, 5))]:
            try:
                cases.append(replay(directory, K, historical[2], frozen) if kind == "replay"
                             else fresh(directory, K, historical[K], frozen))
            except Exception as error:
                row = {"kind": "owned_stage_continuation" if kind == "replay" else "fresh_normal_API_fit",
                       "K": K, "status": "incomplete_or_failed", "error": str(error)}
                cases.append(row)
                errors.append(row)
    except Exception:
        errors.append({"stage": "source_plan_tests_reviews", "error": traceback.format_exc()})
    verified_fits = [case for case in cases if case["kind"] == "fresh_normal_API_fit" and case["status"] == "verified"]
    verified_replays = [case for case in cases if case["kind"] == "owned_stage_continuation" and case["status"] == "verified"]
    if not errors:
        try:
            final_frozen, _ = freeze(directory)
            require(final_frozen == report["source_manifest"]
                    and sha(directory / "SOURCE_MANIFEST.json") == report["source_manifest_sha256"]
                    and sha(directory / "PLAN.json") == report["plan_sha256"],
                    "Frozen source or planned protocol changed during sealing")
        except Exception:
            errors.append({"stage": "final_frozen_source_check", "error": traceback.format_exc()})
    complete = not errors and len(verified_fits) == 4 and len(verified_replays) == 2
    files = [path for path in directory.rglob("*") if path.is_file()]
    logged_jobs = [evidence for case in cases for evidence in case.get("jobs", [])] + list(tests.values())
    report.update(status="complete" if complete else "incomplete", sealed=now(), cases=cases, errors=errors,
                  tests=tests, reviews=reviews, fresh_fits_verified=len(verified_fits), replays_verified=len(verified_replays),
                  successful_K=[case["K"] for case in verified_fits], pending_or_failed_K=[K for K in (2, 3, 4, 5)
                    if K not in {case["K"] for case in verified_fits}],
                  fresh_fit_total_seconds=sum(case["fit_seconds"] for case in verified_fits),
                  fresh_fit_logged_total_seconds=sum(case["logged_seconds"] for case in verified_fits),
                  fit_peak_RSS_bytes=max([case["peak_RSS_bytes"] for case in verified_fits], default=None),
                  all_logged_tasks_total_seconds=sum(item["status"]["elapsed_sec"] for item in logged_jobs),
                  all_logged_tasks_peak_RSS_bytes=max([item["status"]["peak_rss_bytes"] for item in logged_jobs], default=None),
                  disk_before_sealing={"files": len(files), "bytes": sum(path.stat().st_size for path in files),
                      "temporary_files": sum(path.suffix == ".tmp" for path in files)},
                  BIC_worse_K=[case["K"] for case in verified_fits if case["BIC_worse_beyond_rounding"]],
                  limitations=["Owned endpoint continuations are diagnostic and do not count as fresh fits.",
                    "Public conv1, optimizer-reported precision and independently reproduced raw-information precision are separate fields.",
                    "Original public start controls are retained, but the changed precision backend/search work and checkpoint I/O differ. Timing differences are descriptive, not a matched speed benchmark.",
                    "Raw information uses the original full-score and eigenvalue cutoffs; convergence is not global-optimum or statistical-identification proof.",
                    "Hourly full SICdb success does not establish direct minute-level input readiness. A single subject exceeding the batch budget remains an explicit unsupported case.",
                    "Historical K2 runtime engine/checkpoint digests were not recorded contemporaneously; recovered driver, original event checks and reconstructed stage scores bind the owned continuation."],
                  reporter_sha256=sha(__file__), reporter_elapsed_sec=time.perf_counter() - started)
    columns = ("kind", "K", "N", "L", "M", "status", "public_conv", "optimizer_precision_reported",
               "independently_reproduced_precision", "new_loglik", "new_BIC", "historical_loglik", "historical_BIC",
               "BIC_difference", "historical_class_ARI", "full_score", "minimum_information_eigenvalue",
               "information_cutoff", "fit_seconds", "historical_fit_seconds", "logged_seconds", "peak_RSS_bytes",
               "GPU_peak_allocated_bytes", "class_warning_codes", "error")
    with table_path.open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for case in cases:
            writer.writerow({key: case.get(key) for key in columns})
        stream.flush()
        os.fsync(stream.fileno())
    report["comparison_table_sha256"] = sha(table_path)
    with output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    old_status = read(directory / "STATUS.json") if (directory / "STATUS.json").exists() else {}
    atomic_json(directory / "STATUS.json", {**old_status, "state": "completed" if complete else "incomplete",
        "sealed": True, "updated": now(), "fresh_fits_verified": len(verified_fits),
        "replays_verified": len(verified_replays), "report_sha256": sha(output), "R_used": False})
    print(json.dumps({"status": report["status"], "fresh_fits_verified": len(verified_fits),
                      "replays_verified": len(verified_replays), "report": str(output)}), flush=True)
    return 0 if complete else 1


if __name__ == "__main__":
    raise SystemExit(main())
