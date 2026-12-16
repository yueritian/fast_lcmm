"""Regenerate a private R partition for the optional SICdb timing comparison."""
import argparse
import csv
import importlib.util
import os
from pathlib import Path
import shutil
import sys
import time

from common import ARCHIVE, ROOT, job, load, sha, write
from run_current_timing import labels


def prepare_data(frame, scale):
    columns = ["ID", "Time", "log_lactate", "log_creatinine"]
    data = frame[columns].dropna().sort_values(["ID", "Time"]).reset_index(drop=True)
    if len(data) != 1872 or data.ID.nunique() != 50:
        raise ValueError("Expected the audited 50-stay subset")
    data["Time01"] = data.Time / 72.
    for marker in columns[2:]:
        mean, sd = float(data[marker].mean()), float(data[marker].std(ddof=1))
        if (abs(mean - scale[marker]["mean"]) > 1e-12 or
                abs(sd - scale[marker]["sd"]) > 1e-12):
            raise ValueError("Subset scaling differs from the reference")
        data[marker] = (data[marker] - mean) / sd
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--audit-report", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--authorized-sicdb", action="store_true", required=True)
    parser.add_argument("--rscript", default=shutil.which("Rscript") or "Rscript")
    parser.add_argument("--run-r", action="store_true", help="Explicitly run one serial R fit")
    args = parser.parse_args()
    out = args.out.resolve()
    if out.is_relative_to(ROOT):
        parser.error("Use a new private folder outside the checkout")
    import pandas as pd
    start = time.perf_counter()
    contract = load(ARCHIVE / "contracts/subset50.json")
    spec = importlib.util.spec_from_file_location("fixed_protocol", ARCHIVE / "replicate.py")
    protocol = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(protocol)
    check = protocol.guarded_input(args.input, contract, args.audit_report)
    data = prepare_data(pd.read_csv(args.input), contract["scale"])
    out.mkdir(parents=True, exist_ok=False)
    target = out / "sicdb_core2.csv"
    data.to_csv(target, index=False, float_format="%.17g")
    info = dict(input_sha256=sha(args.input), prepared_sha256=sha(target), audit=check,
                seed=20260703, starts=5, python=sys.version, pandas=pd.__version__, state="prepared")
    write(out / "REFERENCE.json", info)
    if args.run_r:
        for key in ["OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"]:
            os.environ[key] = "1"
        driver = ROOT / "replication/current_timing_reference.R"
        native = out / "native"
        job(out, "serial_r", [args.rscript, "--vanilla", driver, target, native,
                             "sicdb_core2", "model", 1, 5, info["seed"]],
            timeout=3600, max_rss=3., allow_r=True, min_available_gib=3.25)
        with (native / "RESULT.csv").open(encoding="utf-8-sig", newline="") as f:
            result = next(csv.DictReader(f))
        posterior = native / "postprob.csv"
        if int(result["conv"]) != 1 or len(labels(posterior)) != 50:
            raise RuntimeError("Incomplete reference. Inspect the private logs.")
        info.update(state="completed", posterior_sha256=sha(posterior),
                    R=result["R"], lcmm=result["lcmm"], reference_BIC=result["BIC"])
    info["elapsed_sec"] = time.perf_counter() - start
    write(out / "REFERENCE.json", info)
    print(info)


if __name__ == "__main__":
    main()
