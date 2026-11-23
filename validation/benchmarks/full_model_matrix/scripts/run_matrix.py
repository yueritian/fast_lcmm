from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[4]
SINGLE_RUNNER = ROOT / "validation" / "benchmarks" / "synthetic_method_suite" / "run_fast_lcmm.py"
MULTI_RUNNER = ROOT / "validation" / "benchmarks" / "multi_marker_suite" / "run_fast_lcmm.py"


def _run(command: list[str]) -> None:
    print("RUN", " ".join(command), flush=True)
    subprocess.run(command, check=True, cwd=ROOT)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the FastLCMM K2-K5 model-family matrix.")
    parser.add_argument("--single-input", required=True)
    parser.add_argument("--multi-input", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--k-values", default="2,3,4,5")
    parser.add_argument("--rep", type=int, default=5)
    parser.add_argument("--maxiter", type=int, default=None,
                        help="legacy override applied to both single and multivariate fits")
    parser.add_argument("--single-maxiter", type=int, default=30)
    parser.add_argument("--multi-maxiter", type=int, default=30)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--dtype", default="auto")
    parser.add_argument("--seed", type=int, default=20260710)
    parser.add_argument("--gh-nodes", type=int, default=5)
    parser.add_argument("--start-strategies", default=None)
    parser.add_argument("--include-thresholds", action="store_true")
    args = parser.parse_args()

    out = Path(args.out)
    k_values = [int(value.strip()) for value in args.k_values.split(",") if value.strip()]
    single_maxiter = int(args.maxiter) if args.maxiter is not None else int(args.single_maxiter)
    multi_maxiter = int(args.maxiter) if args.maxiter is not None else int(args.multi_maxiter)
    single_methods = "hlme_random_intercept,hlme_random_slope,hlme_classmb,lcmm_linear,lcmm_beta,lcmm_splines"
    multi_methods = "mult_linear_linear,mult_linear_beta,mult_linear_splines"

    for k in k_values:
        single_common = ["--rep", str(args.rep), "--maxiter", str(single_maxiter), "--ng", str(k), "--device", args.device, "--seed", str(args.seed)]
        multi_common = ["--rep", str(args.rep), "--maxiter", str(multi_maxiter), "--ng", str(k), "--device", args.device]
        _run([
            sys.executable, str(SINGLE_RUNNER), "--input", args.single_input,
            "--out", str(out / f"single_k{k}"), "--methods", single_methods, *single_common,
        ])
        multi_command = [
            sys.executable, str(MULTI_RUNNER), "--input", args.multi_input,
            "--out", str(out / f"multi_k{k}"), "--methods", multi_methods,
            "--gh-nodes", str(args.gh_nodes), "--dtype", args.dtype,
            "--seed", str(args.seed), *multi_common,
        ]
        if args.start_strategies:
            multi_command.extend(["--start-strategies", args.start_strategies])
        _run(multi_command)
        if args.include_thresholds:
            _run([
                sys.executable, str(SINGLE_RUNNER), "--input", args.single_input,
                "--out", str(out / f"single_thresholds_k{k}"),
                "--methods", "lcmm_thresholds", *single_common,
            ])
            _run([
                sys.executable, str(MULTI_RUNNER), "--input", args.multi_input,
                "--out", str(out / f"multi_thresholds_k{k}"),
                "--methods", "mult_linear_thresholds", "--gh-nodes", str(args.gh_nodes),
                "--dtype", args.dtype, "--seed", str(args.seed), *multi_common,
            ])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
