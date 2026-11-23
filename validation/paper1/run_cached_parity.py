"""Run selected FastLCMM comparisons against frozen R outputs, one process per case."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import subprocess
import shutil
import sys
import time
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).parent))
from run_logged_job import atomic_json, now

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    parser.add_argument("--cases", default="")
    parser.add_argument("--attempt", default="a")
    args = parser.parse_args()
    root = Path(args.out).resolve()
    cases = json.loads((root / "oracle_manifest.json").read_text(encoding="utf-8"))
    selected = set(args.cases.split(",")) if args.cases else None
    records = []
    for item in cases:
        name = item["case"]
        if selected and name not in selected:
            continue
        job = "parity_" + name + "_" + args.attempt
        destination = Path(item["output"])
        if args.attempt != "a":
            destination = root / ("parity_" + args.attempt) / name
            destination.mkdir(parents=True, exist_ok=False)
            for filename in item["sha256"]:
                shutil.copy2(Path(item["r_reference"]) / filename, destination / filename)
        command = [sys.executable, "-u",
                   str(ROOT / "validation/benchmarks" / item["suite"] / "run_fast_lcmm.py"),
                   "--input", str(destination / "input.csv"), "--out", str(destination),
                   "--methods", name, "--ng", "2", "--rep", "5", "--maxiter", "50",
                   "--device", "cuda"]
        if item["suite"] == "multi_marker_suite":
            command += ["--dtype", "float64", "--start-strategies", "lcmm_gridsearch_like",
                        "--seed", "20260703"]
        else:
            command += ["--seed", "13"]
        wrapper = [sys.executable, "-u", str(ROOT / "validation/paper1/run_logged_job.py"),
                   "--out", str(root), "--job", job, "--timeout", "360", "--", *command]
        print(f"[{now()}] START {name}", flush=True)
        with (root / ("controller_" + args.attempt + ".log")).open("ab", buffering=0) as log:
            code = subprocess.call(wrapper, cwd=ROOT, stdout=log, stderr=log)
        record = {"case": name, "job": job, "runner_exit": code, "R_rerun": False}
        summary = destination / "comparison_summary.csv"
        if summary.exists():
            frame = pd.read_csv(summary)
            row = frame.loc[frame["method"] == name].iloc[0].to_dict()
            record["metrics"] = {key: (None if pd.isna(value) else value)
                                 for key, value in row.items()}
        records.append(record)
        atomic_json(root / ("parity_progress_" + args.attempt + ".json"), records)
        print(f"[{now()}] FINISH {name} child_exit={code} metrics={json.dumps(record.get('metrics', {}))}", flush=True)
    return 0 if all(row["runner_exit"] == 0 for row in records) else 1

if __name__ == "__main__":
    raise SystemExit(main())

