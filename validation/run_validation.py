from __future__ import annotations

import argparse
import csv
import os
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RSCRIPT = Path(r"C:\Program Files\R\R-4.5.1\bin\x64\Rscript.exe")
# Threshold links are implemented, but they are computationally much heavier
# than the regular Gaussian/beta/splines paths. Keep the default formal suites
# on the non-threshold path; run thresholds explicitly with --single-methods or
# --suite thresholds-special when that evidence is needed.
DEFAULT_SINGLE_METHODS = "hlme_random_intercept,hlme_random_slope,hlme_classmb,lcmm_linear,lcmm_beta,lcmm_splines"
DEFAULT_MULTI_METHODS = "mult_linear_linear,mult_linear_beta,mult_linear_splines"
DEFAULT_SCALE_METHODS = "hlme_random_intercept,hlme_random_slope,lcmm_beta,mult_linear_linear,mult_linear_beta"
DEFAULT_DIFFICULTY_METHODS = "hlme_random_intercept,lcmm_beta,mult_linear_linear,mult_linear_beta"
DEFAULT_K_METHODS = "hlme_random_intercept,lcmm_beta,mult_linear_linear,mult_linear_beta"


def run(cmd: list[str],
        cwd: Path,
        env: dict[str, str],
        log_file: Path | None = None,
        timeout_sec: int | None = None) -> int:
    print("+ " + " ".join(cmd), flush=True)
    try:
        if log_file is None:
            return subprocess.run(cmd, cwd=cwd, env=env, timeout=timeout_sec).returncode
        log_file.parent.mkdir(parents=True, exist_ok=True)
        with log_file.open("w", encoding="utf-8") as handle:
            proc = subprocess.run(
                cmd, cwd=cwd, env=env, stdout=handle,
                stderr=subprocess.STDOUT, text=True, timeout=timeout_sec,
            )
        return proc.returncode
    except subprocess.TimeoutExpired:
        msg = f"TIMEOUT after {timeout_sec} seconds: {' '.join(cmd)}\n"
        print(msg, flush=True)
        if log_file is not None:
            log_file.parent.mkdir(parents=True, exist_ok=True)
            with log_file.open("a", encoding="utf-8") as handle:
                handle.write("\n" + msg)
        return 124


def passed(summary_path: Path, method: str) -> tuple[bool, str]:
    if not summary_path.exists():
        return False, f"missing {summary_path}"
    with summary_path.open("r", encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            if row.get("method") == method:
                status = row.get("status", "")
                error = row.get("error", "")
                if status:
                    return status == "PASS", error
                # Older/simpler R scripts write one row only when the fit
                # completed, without a separate status column.
                return True, error
    return False, f"method {method} not found"


def split_methods(methods: str) -> list[str]:
    return [m.strip() for m in methods.split(",") if m.strip()]


def split_subjects(subjects: str) -> list[int]:
    return [int(x.strip()) for x in subjects.split(",") if x.strip()]


def dataset_suffix(difficulty: str) -> str:
    return "" if difficulty == "moderate" else f"_{difficulty}"


def main() -> int:
    parser = argparse.ArgumentParser(description="Unified generated-data R-vs-FastLCMM validation runner")
    parser.add_argument("--suite", choices=["all", "single", "multi", "scale", "difficulty", "k-selection", "thresholds-special"], default="all")
    parser.add_argument("--generate-data", action="store_true")
    parser.add_argument("--skip-r", action="store_true")
    parser.add_argument("--skip-fast", action="store_true")
    parser.add_argument("--rscript", default=str(DEFAULT_RSCRIPT))
    parser.add_argument("--r-workers", type=int, default=4)
    parser.add_argument("--rep", type=int, default=50)
    parser.add_argument("--maxiter", type=int, default=10)
    parser.add_argument("--ng", type=int, default=2)
    parser.add_argument("--subjects", default="500")
    parser.add_argument("--thresholds-subjects", type=int, default=100)
    parser.add_argument("--timepoints", type=int, default=24)
    parser.add_argument("--difficulty", default="moderate")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", default="float64")
    parser.add_argument("--gh-nodes", type=int, default=10)
    parser.add_argument("--optimizer-strategy", default="staged")
    parser.add_argument("--start-strategies", default=None)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--r-thresholds-nmc", type=int, default=100)
    parser.add_argument("--single-methods", default=DEFAULT_SINGLE_METHODS)
    parser.add_argument("--multi-methods", default=DEFAULT_MULTI_METHODS)
    parser.add_argument("--scale-methods", default=DEFAULT_SCALE_METHODS)
    parser.add_argument("--difficulty-methods", default=DEFAULT_DIFFICULTY_METHODS)
    parser.add_argument("--k-methods", default=DEFAULT_K_METHODS)
    parser.add_argument("--k-values", default="1,2,3,4")
    parser.add_argument("--allow-long-thresholds-r", action="store_true")
    parser.add_argument("--timeout-sec", type=int, default=7200)
    parser.add_argument("--out-root", default=str(ROOT / "validation" / "reports" / "benchmarks"))
    args = parser.parse_args()

    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT / "src") + os.pathsep + str(ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    env["PYTHONIOENCODING"] = "utf-8"
    out_root = Path(args.out_root)
    single_suite_dir = ROOT / "validation" / "benchmarks" / "synthetic_method_suite"
    multi_suite_dir = ROOT / "validation" / "benchmarks" / "multi_marker_suite"

    def generate_dataset(subjects: int, difficulty: str) -> int:
        return run([
            sys.executable,
            str(ROOT / "validation" / "benchmarks" / "generated_data" / "generate_data.py"),
            "--subjects", str(subjects),
            "--timepoints", str(args.timepoints),
            "--difficulty", difficulty,
        ], ROOT, env, timeout_sec=args.timeout_sec)

    def run_single_case(method: str, subjects: int, difficulty: str, ng: int, rep: int, out_group: str) -> int:
        suffix = dataset_suffix(difficulty)
        single_input = ROOT / "validation" / "data" / "generated" / "single_marker" / f"single_marker_n{subjects}_t{args.timepoints}{suffix}.csv"
        if not single_input.exists():
            code = generate_dataset(subjects, difficulty)
            if code != 0:
                return code
        out = out_root / out_group / f"single_n{subjects}_t{args.timepoints}_{difficulty}_k{ng}_rep{rep}_maxiter{args.maxiter}_rworkers{args.r_workers}" / method
        print(f"\n=== single method={method} n={subjects} difficulty={difficulty} k={ng} rep={rep} ===", flush=True)
        if not args.skip_r:
            code = run([args.rscript, "--vanilla", str(single_suite_dir / "reference.R"), str(single_input), str(out), str(rep), str(args.maxiter), method, str(args.r_workers), str(ng)], ROOT, env, out / f"{method}_r_run.log", timeout_sec=args.timeout_sec)
            if code != 0:
                return code
            ok, error = passed(out / "r_summary.csv", method)
            if not ok:
                print(f"R reference did not pass for {method}: {error}", flush=True)
                return 1
        if not args.skip_fast:
            code = run([sys.executable, str(single_suite_dir / "run_fast_lcmm.py"), "--input", str(single_input), "--out", str(out), "--rep", str(rep), "--maxiter", str(args.maxiter), "--ng", str(ng), "--device", args.device, "--seed", str(args.seed), "--methods", method], ROOT, env, out / f"{method}_fast_run.log", timeout_sec=args.timeout_sec)
            if code != 0:
                return code
        return 0

    def run_multi_case(method: str, subjects: int, difficulty: str, ng: int, rep: int, out_group: str, allow_long_thresholds: bool) -> int:
        suffix = dataset_suffix(difficulty)
        multi_input = ROOT / "validation" / "data" / "generated" / "multi_marker" / f"multi_marker_n{subjects}_t{args.timepoints}{suffix}.csv"
        if not multi_input.exists():
            code = generate_dataset(subjects, difficulty)
            if code != 0:
                return code
        out = out_root / out_group / f"multi_n{subjects}_t{args.timepoints}_{difficulty}_k{ng}_rep{rep}_maxiter{args.maxiter}_rworkers{args.r_workers}" / method
        print(f"\n=== multi method={method} n={subjects} difficulty={difficulty} k={ng} rep={rep} ===", flush=True)
        run_r = not args.skip_r
        if method == "mult_linear_thresholds" and not allow_long_thresholds:
            run_r = False
            print("Skipping full R mult_linear_thresholds by default.", flush=True)
        if run_r:
            r_cmd = [args.rscript, "--vanilla", str(multi_suite_dir / "reference.R"), str(multi_input), str(out), str(rep), str(args.maxiter), method, str(args.r_workers), str(ng)]
            if method == "mult_linear_thresholds":
                r_cmd.append(str(args.r_thresholds_nmc))
            code = run(r_cmd, ROOT, env, out / f"{method}_r_run.log", timeout_sec=args.timeout_sec)
            if code != 0:
                return code
            ok, error = passed(out / "r_summary.csv", method)
            if not ok:
                print(f"R reference did not pass for {method}: {error}", flush=True)
                return 1
        if not args.skip_fast:
            fast_cmd = [sys.executable, str(multi_suite_dir / "run_fast_lcmm.py"), "--input", str(multi_input), "--out", str(out), "--rep", str(rep), "--maxiter", str(args.maxiter), "--ng", str(ng), "--device", args.device, "--dtype", args.dtype, "--gh-nodes", str(args.gh_nodes), "--optimizer-strategy", args.optimizer_strategy, "--seed", str(args.seed), "--methods", method]
            if args.start_strategies:
                fast_cmd.extend(["--start-strategies", args.start_strategies])
            code = run(fast_cmd, ROOT, env, out / f"{method}_fast_run.log", timeout_sec=args.timeout_sec)
            if code != 0:
                return code
        return 0

    if args.suite in {"all", "single"}:
        for subjects in split_subjects(args.subjects):
            for method in split_methods(args.single_methods):
                code = run_single_case(method, subjects, "moderate", args.ng, args.rep, "main_parity")
                if code != 0:
                    return code
    if args.suite in {"all", "multi"}:
        for subjects in split_subjects(args.subjects):
            for method in split_methods(args.multi_methods):
                code = run_multi_case(method, subjects, "moderate", args.ng, args.rep, "main_parity", args.allow_long_thresholds_r)
                if code != 0:
                    return code
    if args.suite == "thresholds-special":
        return run_multi_case("mult_linear_thresholds", args.thresholds_subjects, "moderate", 2, args.rep, "thresholds_special", True)
    if args.suite == "scale":
        for subjects in split_subjects(args.subjects):
            for method in split_methods(args.scale_methods):
                code = run_multi_case(method, subjects, "moderate", 2, 20, "scale", False) if method.startswith("mult_") else run_single_case(method, subjects, "moderate", 2, 20, "scale")
                if code != 0:
                    return code
    if args.suite == "difficulty":
        for difficulty in [x.strip() for x in args.difficulty.split(",") if x.strip()]:
            for method in split_methods(args.difficulty_methods):
                code = run_multi_case(method, 500, difficulty, 2, 20, "difficulty", False) if method.startswith("mult_") else run_single_case(method, 500, difficulty, 2, 20, "difficulty")
                if code != 0:
                    return code
    if args.suite == "k-selection":
        for ng in [int(x) for x in args.k_values.split(",") if x.strip()]:
            for method in split_methods(args.k_methods):
                code = run_multi_case(method, 500, "moderate", ng, 20, "k_selection", False) if method.startswith("mult_") else run_single_case(method, 500, "moderate", ng, 20, "k_selection")
                if code != 0:
                    return code

    print("\nValidation run finished.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
