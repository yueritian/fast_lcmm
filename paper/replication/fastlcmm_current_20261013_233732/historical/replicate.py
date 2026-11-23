"""Portable replication controller. Imported only when explicitly run by a reader.

Default mode only verifies packaged files. R is off unless --with-r is supplied.
Clinical inputs must stay in the reader's separately authorized local directory.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

PACKAGE = Path(__file__).resolve().parent
ROOT = PACKAGE
OPTIONS = None

def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()

def run_job(out, name, command, timeout=1200, allow_r=False):
    """Durable stdout/stderr, resource records and bounded child lifetime."""
    wrapper = ROOT / "validation/paper1/run_logged_job.py"
    cmd = [sys.executable, str(wrapper), "--out", str(out), "--job", name,
           "--timeout", str(timeout), "--max-rss-gib", str(OPTIONS.max_rss_gib), "--sample-seconds", "0.5"]
    if allow_r:
        cmd.append("--allow-r")
    cmd += ["--", *map(str, command)]
    code = subprocess.call(cmd, cwd=ROOT, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    if code:
        raise RuntimeError(f"{name} stopped; retained logs: {out / 'jobs' / name}")

def prepare_case(entry, out):
    target = out / entry["name"]
    target.mkdir(parents=True, exist_ok=False)
    for path in (ROOT / entry["directory"]).glob("*.csv"):
        shutil.copy2(path, target / path.name)
    return target

def activate_source(label, out):
    """Create a separate source workspace for the selected historical code."""
    global ROOT
    ROOT = PACKAGE
    if label == "current":
        return
    workspace = out / "source_workspaces" / label
    if not workspace.exists():
        workspace.mkdir(parents=True)
        for directory in ("validation", "paper/scripts", "paper/tables", "public_synthetic"):
            shutil.copytree(PACKAGE / directory, workspace / directory)
        shutil.copytree(PACKAGE / "source_snapshots" / label / "src", workspace / "src")
        for name in ("REPLICATION_PLAN.json", "replication_demo.py", "replication_case_worker.py"):
            shutil.copy2(PACKAGE / name, workspace / name)
        selected = {"snapshot": label, "source_file_hashes": {
            p.relative_to(workspace).as_posix(): digest(p) for p in sorted((workspace / "src").rglob("*.py"))}}
        (workspace / "SOURCE_SELECTION.json").write_text(json.dumps(selected, indent=2), encoding="utf-8")
    ROOT = workspace


def public_runs(args, out, plan):
    selection = set(args.select.split(",")) if args.select else set()
    entries = plan["truth_cases"] if args.mode == "truth" else plan["public_cases"]
    for entry in entries:
        if selection and entry["name"] not in selection:
            continue
        label = entry["source_snapshot"] if args.source_snapshot == "auto" else args.source_snapshot
        activate_source(label, out)
        if args.mode == "truth":
            run_job(out, entry["name"], [sys.executable, "-u",
                ROOT / "validation/benchmarks/simulation_truth_recovery/scripts/fit_truth_recovery.py",
                "--input", ROOT / entry["directory"] / "input.csv", "--out", out / entry["name"],
                "--markers", "4", "--k-values", ",".join(map(str, entry["candidate_K"])),
                "--rep", "10", "--maxiter", "20", "--minit-maxiter", "30",
                "--device", args.device, "--dtype", "float64", "--seed", str(entry["seed"]),
                "--start-strategies", "random_minit", "--durable-checkpoints"], timeout=1200)
            continue
        case = prepare_case(entry, out)
        (case / "REPLAY_PROTOCOL.json").write_text(json.dumps({**entry,
            "selected_source": label, "device": args.device, "R_recomputed": args.with_r}, indent=2), encoding="utf-8")
        if args.with_r:
            paired = entry["N"] == 500 and entry["method"] in {"lcmm_linear", "mult_linear_linear"}
            if paired:
                r_out = case / "R_durable"
                script = ROOT / "validation/paper1/run_durable_r_reference.R"
                seed = 20260719 if entry["method"] == "lcmm_linear" else 20260613
                command = [args.rscript, "--vanilla", script, case / "input.csv", r_out,
                           entry["method"], "50", "10", "100", "100", str(seed), "2"]
            else:
                script = ROOT / "validation/benchmarks" / entry["suite"] / "reference.R"
                command = [args.rscript, "--vanilla", script, case / "input.csv", case,
                           str(entry["rep"]), str(entry["maxiter"]), entry["method"], "1", "2"]
                if entry["suite"] == "synthetic_method_suite":
                    command.append("100")
            run_job(out, entry["name"] + "_R", command, timeout=3600, allow_r=True)
            if paired:
                with (r_out / "r_summary.csv").open(encoding="utf-8-sig", newline="") as stream:
                    r_row = next(csv.DictReader(stream))
                r_row["time_sec"] = r_row["workflow_sec"]
                r_row["timing_scope"] = "Complete R model workflow including checkpoint I/O; native fit_sec recorded separately"
                with (case / "r_summary.csv").open("w", encoding="utf-8", newline="") as stream:
                    writer = csv.DictWriter(stream, fieldnames=list(r_row))
                    writer.writeheader()
                    writer.writerow(r_row)
                for suffix in ("postprob", "parameters"):
                    shutil.copy2(r_out / ("r_" + suffix + ".csv"), case / (entry["method"] + "_r_" + suffix + ".csv"))
            (case / "R_RECOMPUTED.json").write_text(json.dumps({"workers": 1}), encoding="utf-8")
        run_job(out, entry["name"] + "_Fast", [sys.executable, "-u", ROOT / "replication_case_worker.py",
            "--out", case, "--case", entry["method"], "--device", args.device,
            "--rep", str(entry["rep"]), "--maxiter", str(entry["maxiter"]),
            "--seed", str(entry["seed"])], timeout=1200)


def verify_restricted_input(path, expected, name, report_path=None):
    actual_sha = digest(path)
    if actual_sha == expected["expected_sha256"]:
        return "exact_frozen_file_hash"
    if report_path:
        report = json.loads(Path(report_path).read_text(encoding="utf-8"))
        candidate = report.get("candidate", {}).get(name, {})
        reference = report.get("files", {}).get(name, {})
        comparison = candidate.get("comparison", {})
        summary = candidate.get("summary", {})
        valid = (report.get("all_frozen_contracts_pass") is True
            and report.get("candidate_matches_all_computational_inputs") is True
            and reference.get("sha256") == expected["expected_sha256"]
            and candidate.get("sha256") == actual_sha
            and summary.get("N") == expected["N"] and summary.get("L") == expected["L"]
            and comparison.get("same_ID_Time") is True and comparison.get("values_close") is True
            and 0 <= comparison.get("atol", 1) <= 1e-12 and 0 <= comparison.get("rtol", 1) <= 1e-12)
        if valid:
            return "frozen_semantic_audit_at_1e-12"
    raise ValueError(f"{name} differs from the frozen input. Supply a passing audit_frozen.py report; row count alone is insufficient.")


def restricted_runs(args, out, plan):
    if not args.authorized_sicdb:
        raise ValueError("SICdb mode requires your own authorization and --authorized-sicdb")
    contract = plan["restricted_input"]
    if not args.sicdb_input:
        raise ValueError("Supply your own local --sicdb-input; the package does not distribute clinical data")
    input_path = Path(args.sicdb_input).resolve()
    input_checks = {"full": verify_restricted_input(input_path, contract,
        "fastlcmm_primary_0_72h_min12.parquet", args.sicdb_audit_report)}
    script = ROOT / "validation/paper1/run_sicdb_case.py"
    for label, supplied in (("subset50", args.sicdb_subset50), ("subset300", args.sicdb_subset300)):
        if not supplied:
            raise ValueError(f"Full real-data replication also needs your local --sicdb-{label}; neither subset is redistributed")
        input_checks[label] = verify_restricted_input(supplied, plan["restricted_subsets"][label],
            "reference_subset_n50.csv" if label == "subset50" else "reference_subset_n300.csv", args.sicdb_audit_report)
    (out / "RESTRICTED_INPUT_CHECKS.json").write_text(json.dumps(input_checks, indent=2), encoding="utf-8")
    subset50 = Path(args.sicdb_subset50).resolve()
    for strategy in ("lcmm_gridsearch_like", "public_default"):
        for k in (2, 3, 4, 5):
            name = f"n50_{strategy}_k{k}"
            cmd = [sys.executable, "-u", script, "--input", subset50,
                   "--out", out / name, "--markers", "2", "--k", str(k),
                   "--rep", "5", "--maxiter", "10", "--minit-maxiter", "80", "--device", args.device]
            if strategy != "public_default":
                cmd += ["--start-strategies", strategy]
            run_job(out, name, cmd, timeout=1200)
    activate_source("integrated_20261005" if args.source_snapshot == "auto" else args.source_snapshot, out)
    paired_script = ROOT / "validation/paper1/run_sicdb_case.py"
    run_job(out, "Fast_n50_paired", [sys.executable, "-u", paired_script, "--input", subset50,
            "--out", out / "Fast_n50_paired", "--markers", "2", "--k", "2", "--rep", "5",
            "--maxiter", "10", "--minit-maxiter", "100", "--start-strategies", "lcmm_gridsearch_like",
            "--device", args.device], timeout=600)
    activate_source("frozen_20261005" if args.source_snapshot == "auto" else args.source_snapshot, out)
    if args.with_r:
        import pandas as pd
        frame = pd.read_csv(subset50, usecols=["ID", "Time", "log_lactate", "log_creatinine"])
        frame = frame.dropna().sort_values(["ID", "Time"]).reset_index(drop=True)
        frame["Time01"] = frame["Time"] / 72.0
        for col in ("log_lactate", "log_creatinine"):
            frame[col] = (frame[col] - frame[col].mean()) / frame[col].std(ddof=1)
        local_csv = out / "LOCAL_RESTRICTED_N50_STANDARDIZED.csv"
        frame.to_csv(local_csv, index=False)
        run_job(out, "R_n50_paired", [args.rscript, "--vanilla",
                ROOT / "validation/paper1/run_durable_r_reference.R", local_csv, out / "R_n50_paired",
                "sicdb_core2", "5", "10", "100", "100", "20260703", "2"], timeout=900, allow_r=True)
    if args.device == "cuda":
        subset300 = Path(args.sicdb_subset300).resolve()
        minit = out / "n300_common"
        run_job(out, "n300_common", [sys.executable, "-u", script, "--input", subset300,
                "--out", minit, "--k", "2", "--rep", "20", "--maxiter", "50", "--minit-maxiter", "80",
                "--device", "cpu", "--threads", "16", "--minit-only"], timeout=600)
        # Capture starts on CPU once, then exclude this setup from the three pairs.
        starts = out / "n300_saved_starts"
        run_job(out, "n300_saved_starts", [sys.executable, "-u", script, "--input", subset300,
                "--out", starts, "--k", "2", "--rep", "5", "--maxiter", "50",
                "--device", "cpu", "--threads", "16", "--minit-cache", minit / "minit_result.pt"], timeout=600)
        for repeat in range(1, 4):
            order = ("cpu", "cuda") if repeat % 2 else ("cuda", "cpu")
            for device in order:
                name = f"device_n300_r{repeat}_{device}"
                run_job(out, name, [sys.executable, "-u", script, "--input", subset300,
                        "--out", out / name, "--k", "2", "--rep", "5", "--maxiter", "50",
                        "--device", device, "--threads", "16", "--minit-cache", minit / "minit_result.pt",
                        "--initial-state-dir", starts / "checkpoints"], timeout=600)
    baseline = None
    for k in (2, 3, 4, 5):
        name = f"full_k{k}"
        target = out / name
        run_job(out, name, [sys.executable, "-u", script, "--input", input_path,
                "--out", target, "--k", str(k), "--rep", "20", "--maxiter", "50",
                "--minit-maxiter", "80", "--device", args.device, "--threads", "16"], timeout=1200)
        if k == 2:
            baseline = target
    if args.device == "cuda":
        for device in ("cpu", "cuda"):
            name = "device_full_" + device
            cmd = [sys.executable, "-u", script, "--input", input_path,
                   "--out", out / name, "--k", "2", "--rep", "5", "--maxiter", "50",
                   "--device", device, "--threads", "16", "--minit-cache", baseline / "minit_result.pt"]
            if device == "cuda":
                cmd += ["--initial-state-dir", out / "device_full_cpu/checkpoints"]
            run_job(out, name, cmd, timeout=900)
        kernel = ROOT / "validation/paper1/run_saved_kernel_benchmark.py"
        code = "import runpy,sys,torch; torch.set_num_threads(16); p=sys.argv.pop(1); sys.path.insert(0,str(__import__('pathlib').Path(p).parent)); sys.argv[0]=p; runpy.run_path(p,run_name='__main__')"
        run_job(out, "fixed_kernel", [sys.executable, "-u", "-c", code, kernel,
                "--case", baseline, "--out", out / "fixed_kernel", "--repeats", "20"], timeout=180)
    if args.with_r:
        # Standardization uses this exact local input, never a redistributed file.
        import pandas as pd
        cols = ["ID", "Time", "log_lactate", "log_creatinine", "neg_platelets", "neg_pf_ratio"]
        frame = pd.read_parquet(input_path, columns=cols)
        frame = frame.dropna().sort_values(["ID", "Time"]).reset_index(drop=True)
        frame["Time01"] = frame["Time"] / 72.0
        for col in cols[2:]:
            frame[col] = (frame[col] - frame[col].mean()) / frame[col].std(ddof=1)
        clinical = out / "LOCAL_RESTRICTED_STANDARDIZED.csv"
        frame.to_csv(clinical, index=False)
        cmd = [args.rscript, "--vanilla", ROOT / "validation/paper1/run_durable_r_reference.R",
               clinical, out / "R_full", "sicdb_core4", "20", "10", "100", "100", "20260703", "2"]
        # The published experiment ended by timeout; keep all logs and move on.
        try:
            run_job(out, "R_full_budget", cmd, timeout=1800, allow_r=True)
        except RuntimeError:
            status = json.loads((out / "jobs/R_full_budget/status.json").read_text(encoding="utf-8"))
            if status.get("stop_reason") != "timeout":
                raise
    activate_source("integrated_20261005" if args.source_snapshot == "auto" else args.source_snapshot, out)
    paired_script = ROOT / "validation/paper1/run_sicdb_case.py"
    run_job(out, "Fast_full_paired", [sys.executable, "-u", paired_script, "--input", input_path,
            "--out", out / "Fast_full_paired", "--k", "2", "--rep", "20", "--maxiter", "50",
            "--minit-maxiter", "100", "--start-strategies", "lcmm_gridsearch_like",
            "--device", args.device, "--threads", "16"], timeout=1200)


def preflight(args):
    import importlib.metadata as metadata
    versions = {}
    missing = []
    for name in ("numpy", "pandas", "scipy", "scikit-learn", "matplotlib", "patsy", "torch", "psutil", "pyarrow"):
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            missing.append(name)
    report = {"python": sys.version, "executable": sys.executable,
              "dependencies": versions, "missing": missing, "model_jobs": 0, "R_jobs": 0}
    if args.import_check and not missing:
        import fast_lcmm
        import torch
        report.update(fast_lcmm_version=fast_lcmm.__version__, fast_lcmm_file=fast_lcmm.__file__,
                      cuda_available=torch.cuda.is_available(), cuda_runtime=torch.version.cuda)
        report["installed_source_matches_package"] = all(
            (Path(fast_lcmm.__file__).parent / p.name).exists() and
            digest(Path(fast_lcmm.__file__).parent / p.name) == digest(p)
            for p in (PACKAGE / "src/fast_lcmm").glob("*.py"))
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
    return 1 if missing or report.get("installed_source_matches_package") is False else 0


def save_acceptance(out, selection=None):
    from replication_acceptance import collect
    report = collect(PACKAGE, out, selection)
    import datetime
    path = out / "ACCEPTANCE_REPORT.json"
    if path.exists():
        path = out / ("ACCEPTANCE_REPORT_" + datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f") + ".json")
    with path.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
    print(json.dumps({"acceptance_report": str(path), "numeric_acceptance_pass": report["numeric_acceptance_pass"],
                      "failures": report["failures"]}, ensure_ascii=False), flush=True)
    return 0 if report["numeric_acceptance_pass"] else 1


def main():
    global OPTIONS, ROOT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", nargs="?", choices=["verify", "preflight", "plan", "generate", "figures", "demo", "public", "truth", "sicdb", "compare"], default="verify")
    parser.add_argument("--out", help="New output directory outside the immutable package")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--select", default="", help="Comma-separated public/truth task names")
    parser.add_argument("--with-r", action="store_true", help="Explicit opt-in to bounded single-worker R fits")
    parser.add_argument("--rscript", default="Rscript")
    parser.add_argument("--authorized-sicdb", action="store_true")
    parser.add_argument("--sicdb-input")
    parser.add_argument("--sicdb-subset50")
    parser.add_argument("--sicdb-subset300")
    parser.add_argument("--sicdb-audit-report", help="Passing frozen-versus-rebuilt semantic input audit")
    parser.add_argument("--source-snapshot", choices=["auto", "current", "frozen_20261005", "integrated_20261005"], default="auto")
    parser.add_argument("--max-rss-gib", type=float, default=3)
    parser.add_argument("--import-check", action="store_true", help="Check installed library import; no fitting or R")
    args = parser.parse_args()
    OPTIONS = args
    if not 0 < args.max_rss_gib <= 64:
        parser.error("--max-rss-gib must be positive and at most 64")
    if args.with_r and args.mode not in {"public", "sicdb"}:
        parser.error("--with-r applies only to public or sicdb fitting")
    if args.select and args.mode not in {"public", "truth", "compare", "plan"}:
        parser.error("--select applies only to public/truth/compare/plan")
    manifest = json.loads((PACKAGE / "PACKAGE_MANIFEST.json").read_text(encoding="utf-8"))
    errors = []
    for record in manifest["files"]:
        path = PACKAGE / record["path"]
        if not path.is_file() or digest(path) != record["sha256"]:
            errors.append(record["path"])
    if errors:
        raise ValueError(f"Package checksum failures: {errors}")
    print(f"Verified {len(manifest['files'])} packaged files.", flush=True)
    if args.mode == "verify":
        return 0
    if args.mode == "preflight":
        return preflight(args)
    plan = json.loads((PACKAGE / "REPLICATION_PLAN.json").read_text(encoding="utf-8"))
    selection = set(args.select.split(",")) if args.select else set()
    all_names = {e["name"] for e in plan["public_cases"] + plan["truth_cases"]}
    if args.mode in {"public", "truth"}:
        allowed = {e["name"] for e in plan["public_cases" if args.mode == "public" else "truth_cases"]}
        if selection - allowed:
            parser.error(f"Unknown task selection: {sorted(selection - allowed)}")
    elif args.mode == "plan" and selection - all_names:
        parser.error(f"Unknown task selection: {sorted(selection - all_names)}")
    if args.mode == "plan":
        entries = [e for e in plan["public_cases"] + plan["truth_cases"] if not selection or e["name"] in selection]
        print(json.dumps({"tasks": entries, "restricted_inputs": plan["restricted_input"],
                          "resource_limits": {"process_tree_rss_GiB": args.max_rss_gib, "minimum_free_RAM_GiB": 1},
                          "R_enabled": False, "model_execution": False}, ensure_ascii=False, indent=2))
        return 0
    if not args.out:
        parser.error("--out is required for execution or comparison")
    out = Path(args.out).resolve()
    if out == PACKAGE or PACKAGE in out.parents:
        parser.error("Output must be outside the immutable package")
    if args.mode == "compare":
        if not out.is_dir():
            parser.error("Comparison output directory does not exist")
        return save_acceptance(out, selection)
    if args.mode == "sicdb" and not args.authorized_sicdb:
        parser.error("SICdb requires independently authorized local data and --authorized-sicdb")
    out.mkdir(parents=True, exist_ok=False)
    (out / "RUN_PROTOCOL.json").write_text(json.dumps({**vars(args), "python": sys.version,
        "package_manifest_sha256": digest(PACKAGE / "PACKAGE_MANIFEST.json")}, indent=2), encoding="utf-8")
    if args.mode in {"public", "truth"}:
        try:
            public_runs(args, out, plan)
        except BaseException:
            save_acceptance(out, selection or [e["name"] for e in plan["public_cases" if args.mode == "public" else "truth_cases"]])
            raise
        return save_acceptance(out, selection or [e["name"] for e in plan["public_cases" if args.mode == "public" else "truth_cases"]])
    if args.mode == "sicdb":
        activate_source("frozen_20261005" if args.source_snapshot == "auto" else args.source_snapshot, out)
        restricted_runs(args, out, plan)
        return save_acceptance(out)
    if args.mode == "figures":
        run_job(out, "figure_exports", [sys.executable, PACKAGE / "paper/scripts/make_validation_figures_20261005.py",
            "--tables", PACKAGE / "paper/tables/validation_20261005", "--out", out / "figures"], timeout=120)
        code = "import runpy,pathlib,sys; m=runpy.run_path('paper/scripts/make_figures.py'); m['figure1'].__globals__['OUT']=pathlib.Path(sys.argv[1]); m['figure1']()"
        run_job(out, "workflow_export", [sys.executable, "-c", code, out / "figures"], timeout=120)
    elif args.mode == "generate":
        run_job(out, "public_generation", [sys.executable, PACKAGE / "replication_generate.py", "--out", out / "generated"], timeout=120)
    elif args.mode == "demo":
        run_job(out, "public_cpu_demo", [sys.executable, PACKAGE / "replication_demo.py", "--out", out / "demo"], timeout=900)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

