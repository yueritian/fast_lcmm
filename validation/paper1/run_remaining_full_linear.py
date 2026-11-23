"""Continue the original full-input K4/K5 protocol sequentially and durably.

Every case gets a new ordinary K1 initializer and original public fit controls.
A case is saved, independently checked and compared before the next one starts.
Completed K2/K3 evidence is a prerequisite, never an initialization source.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

from run_logged_job import atomic_json, now
from seal_large_linear_validation import ROOT, freeze, fresh, job, read, require, sha


def case_table(directory, plan):
    items = {int(item["K"]): item for item in plan["fresh_cases"]}
    require(len(items) == len(plan["fresh_cases"]) and set(items) == {2, 3, 4, 5},
            "Original full-input K2-K5 plan is required")
    for K, item in items.items():
        require(Path(item["out"]).resolve() == directory / "fresh" / f"full_K{K}",
                "Planned output does not match its owned case directory")
    require(not plan["R_used"] and not plan["truth_used_for_optimization"]
            and all(plan.get(key) is None for key in ("minit_cache", "initial_state_dir", "optimizer_resume")),
            "Controller requires original data-only fits without replay or R")
    require(plan["resource_limits"]["concurrent_heavy_jobs"] == 1, "Heavy jobs must be sequential")
    return items


def source_unchanged(directory, frozen, manifest_digest, plan_digest):
    current, _ = freeze(directory)
    require(current == frozen and sha(directory / "SOURCE_MANIFEST.json") == manifest_digest
            and sha(directory / "PLAN.json") == plan_digest, "Frozen source or original plan changed")


def prerequisite(directory, K, items, progress, frozen):
    case = directory / "fresh" / f"full_K{K}"
    comparison = read(case / "COMPARISON.json")
    matches = [row for row in progress if row.get("K") == K]
    require(len(matches) == 1 and matches[0] == comparison and comparison["status"] == "verified"
            and comparison["public_conv"] == 1 and comparison["independently_reproduced_precision"],
            f"K{K} must be saved, independently verified and compared first")
    require(Path(comparison["historical_case"]).resolve() == Path(items[K]["historical_case"]).resolve(),
            "Prerequisite comparison uses a different historical case")
    verified = read(case / "VERIFIED.json")
    require(verified["verified"] and verified["verification_completed"]
            and verified["engine_sha256"] == frozen["engine_sha256"], "Prerequisite result belongs to another engine")
    for name, checksum in comparison["artifact_sha256"].items():
        require(sha(case / name) == checksum, f"Prior completed artifact changed: K{K}/{name}")
    for suffix in ("", "_verify", "_curvature"):
        current_job = job(directory, f"full_K{K}{suffix}")
        prior = [item for item in comparison["jobs"] if item["name"] == current_job["name"]]
        require(len(prior) == 1 and prior[0] == current_job, "Prerequisite job log or status changed")
    return comparison


def original_case(directory, K, items, plan):
    historical = Path(items[K]["historical_case"]).resolve()
    original = read(historical / "manifest.json")
    require(original["K"] == K and all(original[key] == value for key, value in plan["controls"].items())
            and original["subjects"] == plan["input_dimensions"]["N"]
            and original["rows"] == plan["input_dimensions"]["L"]
            and len(original["markers"]) == plan["input_dimensions"]["M"]
            and not original["R_execution"], "Historical controls/input dimensions differ from the original plan")
    require(sha(Path(original["input"])) == original["input_sha256"], "Original authorized input changed")
    # The frozen runner supplies float64, all-linear links and a random intercept.
    require(original["dtype"] == "float64", "Frozen case runner requires float64")
    case = directory / "fresh" / f"full_K{K}"
    events = directory / "checkpoints" / f"full_K{K}"
    require(not case.exists() and not events.exists()
            and all(not (directory / "jobs" / f"full_K{K}{suffix}").exists()
                    for suffix in ("", "_verify", "_curvature")),
            "Preserve existing outputs; this controller never restarts or overwrites a partial case")
    return historical, original, case, events


def terminate_owned_tree(process):
    if process.poll() is not None:
        return
    # The logger owns its fitter/verifier. No unrelated process is addressed.
    try:
        import psutil
        parent = psutil.Process(process.pid)
        for child in reversed(parent.children(recursive=True)):
            try:
                child.terminate()
            except psutil.NoSuchProcess:
                pass
        process.wait(timeout=15)
    except Exception:
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()


def logged(directory, name, timeout, controls, command, stream):
    limits = controls["resource_limits"]
    argv = [sys.executable, "-X", "utf8", str(ROOT / "validation/paper1/run_logged_job.py"),
            "--out", str(directory), "--job", name, "--timeout", str(timeout),
            "--max-rss-gib", str(limits["max_RSS_GiB"]),
            "--sample-seconds", str(limits["sample_seconds"]), "--", *command]
    child = subprocess.Popen(argv, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT,
                             creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    try:
        code = child.wait()
    except BaseException:
        terminate_owned_tree(child)
        raise
    stream.flush()
    os.fsync(stream.fileno())
    require(code == 0, f"Logged phase failed: {name}; inspect its preserved status/stdout/stderr/checkpoints")
    job(directory, name)


def comparison_worker(directory, K, items, frozen):
    case = directory / "fresh" / f"full_K{K}"
    require(not (case / "COMPARISON.json").exists(), "Do not overwrite a prior comparison")
    result = fresh(directory, K, Path(items[K]["historical_case"]).resolve(), frozen)
    atomic_json(case / "COMPARISON.json", result)
    print(json.dumps({"K": K, "status": result["status"], "full_score": result["full_score"],
                      "BIC_difference": result["BIC_difference"], "historical_class_ARI": result["historical_class_ARI"]}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True)
    parser.add_argument("--indices", default="4,5", help="Ordered remaining K values: 4,5, 4 or 5")
    parser.add_argument("--compare-only", type=int, choices=[4, 5], help=argparse.SUPPRESS)
    args = parser.parse_args()
    directory = Path(args.root).resolve()
    plan = read(directory / "PLAN.json")
    frozen, _ = freeze(directory)
    own_relative = Path(__file__).resolve().relative_to(ROOT).as_posix()
    require(frozen["helper_sha256"].get(own_relative) == sha(__file__), "Freeze this controller before executing it")
    manifest_digest, plan_digest = sha(directory / "SOURCE_MANIFEST.json"), sha(directory / "PLAN.json")
    items = case_table(directory, plan)
    if args.compare_only is not None:
        comparison_worker(directory, args.compare_only, items, frozen)
        source_unchanged(directory, frozen, manifest_digest, plan_digest)
        return 0
    indices = [int(value) for value in args.indices.split(",")]
    require(indices and sorted(set(indices)) == indices and set(indices) <= {4, 5}, "Only ordered remaining K4/K5 are supported")
    log_path = directory / f"remaining_full_controller_{time.strftime('%Y%m%d_%H%M%S')}_{os.getpid()}.log"
    progress = read(directory / "PROGRESS.json")
    require(isinstance(progress, list) and len({row["K"] for row in progress}) == len(progress), "Invalid prior progress ledger")
    current_K, phase = None, "checking_prerequisites"
    def status(state):
        atomic_json(directory / "STATUS.json", {"state": state, "current_K": current_K, "phase": phase,
            "updated": now(), "completed_fresh": len(progress), "total_fresh": len(items),
            "controller_pid": os.getpid(), "controller_log": str(log_path), "R_used": False})
    with log_path.open("x", encoding="utf-8", buffering=1) as stream:
        def event(name, **fields):
            record = {"event": name, "timestamp": now(), "K": current_K, "phase": phase, **fields}
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
            print(json.dumps(record, ensure_ascii=False), flush=True)
        try:
            prerequisite(directory, 2, items, progress, frozen)
            prerequisite(directory, 3, items, progress, frozen)
            event("prerequisites_verified", requested_K=indices)
            for K in indices:
                current_K, phase = K, "planning"
                source_unchanged(directory, frozen, manifest_digest, plan_digest)
                for previous in range(2, K):
                    prerequisite(directory, previous, items, progress, frozen)
                historical, original, case, events = original_case(directory, K, items, plan)
                command = [sys.executable, "-X", "utf8", str(ROOT / "validation/paper1/audit_optimizer_run.py"),
                           "--events", str(events), str(ROOT / "validation/paper1/run_sicdb_case.py"),
                           "--input", original["input"], "--out", str(case), "--k", str(K),
                           "--rep", str(original["rep"]), "--maxiter", str(original["maxiter"]),
                           "--minit-maxiter", str(original["minit_maxiter"]), "--device", original["device"],
                           "--markers", str(len(original["markers"])), "--seed", str(original["seed"])]
                if original["start_strategies"] != "public_default":
                    command += ["--start-strategies", original["start_strategies"]]
                phase = "fresh_fit"
                status("running")
                event("phase_started")
                logged(directory, f"full_K{K}", plan["resource_limits"]["fit_timeout_sec"], plan, command, stream)
                source_unchanged(directory, frozen, manifest_digest, plan_digest)
                phase = "saved_result_verification"
                status("running")
                event("phase_started")
                logged(directory, f"full_K{K}_verify", plan["resource_limits"]["audit_timeout_sec"], plan,
                       [sys.executable, "-X", "utf8", str(ROOT / "validation/paper1/verify_full_linear_result.py"),
                        "--case", str(case), "--out", str(case / "VERIFIED.json")], stream)
                source_unchanged(directory, frozen, manifest_digest, plan_digest)
                phase = "independent_full_information"
                status("running")
                event("phase_started")
                logged(directory, f"full_K{K}_curvature", plan["resource_limits"]["audit_timeout_sec"], plan,
                       [sys.executable, "-X", "utf8", str(ROOT / "validation/paper1/audit_large_linear_state.py"),
                        "--case", str(case), "--state", str(case / "fitted_result.pt"),
                        "--out", str(case / "curvature"), "--threads", "1"], stream)
                source_unchanged(directory, frozen, manifest_digest, plan_digest)
                phase = "comparison"
                status("running")
                event("phase_started")
                # Isolate Pandas comparison memory from the next GPU fitter.
                result = subprocess.run([sys.executable, "-X", "utf8", str(Path(__file__).resolve()),
                    "--root", str(directory), "--compare-only", str(K)], cwd=ROOT,
                    stdout=stream, stderr=subprocess.STDOUT,
                    timeout=plan["resource_limits"]["audit_timeout_sec"],
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
                require(result.returncode == 0, "Independent saved comparison failed")
                source_unchanged(directory, frozen, manifest_digest, plan_digest)
                comparison = read(case / "COMPARISON.json")
                require(comparison["status"] == "verified", "Case comparison has not passed")
                progress.append(comparison)
                atomic_json(directory / "PROGRESS.json", progress)
                phase = "compared"
                status("compared")
                event("case_saved_verified_compared", full_score=comparison["full_score"],
                      BIC_difference=comparison["BIC_difference"], historical_class_ARI=comparison["historical_class_ARI"],
                      fit_seconds=comparison["fit_seconds"], peak_RSS_bytes=comparison["peak_RSS_bytes"])
            phase = "controller_completed"
            status("compared")
            event("controller_completed", completed_fresh=len(progress), total_fresh=len(items),
                  next_step="Seal the complete evidence; this controller does not edit the paper or package.")
        except BaseException:
            error = traceback.format_exc()
            atomic_json(directory / f"CONTROLLER_ERROR_{os.getpid()}.json", {"K": current_K, "phase": phase,
                "updated": now(), "traceback": error, "controller_log": str(log_path), "R_used": False})
            status("failed")
            event("controller_stopped", error=error, completed_fresh=len(progress))
            raise
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
