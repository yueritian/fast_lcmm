from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]


def run(cmd: list[str]) -> None:
    print(" ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=str(ROOT), check=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--rep", type=int, default=50)
    parser.add_argument("--maxiter", type=int, default=10)
    parser.add_argument("--ng", type=int, default=2)
    parser.add_argument("--r-workers", type=int, default=4)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--methods", default="all")
    parser.add_argument("--skip-r", action="store_true")
    parser.add_argument("--rscript", default=r"C:\Program Files\R\R-4.5.1\bin\x64\Rscript.exe")
    args = parser.parse_args()

    suite = ROOT / "validation" / "benchmarks" / "synthetic_method_suite"
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if not args.skip_r:
        run([args.rscript, "--vanilla", str(suite / "reference.R"), args.input, str(out), str(args.rep), str(args.maxiter), args.methods, str(args.r_workers), str(args.ng)])
    run([sys.executable, str(suite / "run_fast_lcmm.py"), "--input", args.input, "--out", str(out), "--rep", str(args.rep), "--maxiter", str(args.maxiter), "--ng", str(args.ng), "--device", args.device, "--methods", args.methods])


if __name__ == "__main__":
    main()

