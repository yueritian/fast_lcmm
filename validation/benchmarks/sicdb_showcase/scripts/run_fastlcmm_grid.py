"""Run the full FastLCMM multiorgan shock grid from this transfer package."""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO_ROOT / "src"))

from fast_lcmm import multlcmm

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
INPUT = PACKAGE_ROOT / "input" / "fastlcmm_primary_0_72h_min12.parquet"
OUTPUT_ROOT = PACKAGE_ROOT / "outputs" / "fastlcmm_primary_grid"
LOG_DIR = PACKAGE_ROOT / "logs"
FORMULA = "log_lactate + log_creatinine + neg_platelets + neg_pf_ratio ~ Time01 + I(Time01^2)"
OUTCOMES = ["log_lactate", "log_creatinine", "neg_platelets", "neg_pf_ratio"]


def parse_k_values(raw: str) -> list[int]:
    values = [int(x.strip()) for x in raw.split(",") if x.strip()]
    if not values:
        raise ValueError("At least one K value is required")
    return values


def log_line(log_path: Path, message: str) -> None:
    line = f"[{datetime.now().isoformat(timespec='seconds')}] {message}"
    print(line, flush=True)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def load_input(path: Path, subjects: int | None, seed: int) -> pd.DataFrame:
    cols = ["ID", "Time", *OUTCOMES]
    df = pd.read_parquet(path, columns=cols)
    if subjects and subjects > 0:
        ids = pd.Series(df["ID"].unique())
        if subjects < len(ids):
            ids = ids.sample(n=subjects, random_state=seed)
            df = df[df["ID"].isin(set(ids.tolist()))].copy()
    df = df.sort_values(["ID", "Time"]).reset_index(drop=True)
    df["Time01"] = df["Time"] / 72.0
    for column in OUTCOMES:
        scale = float(df[column].std(ddof=1))
        if scale > 0:
            df[column] = (df[column] - float(df[column].mean())) / scale
    return df


def fit_one(
    df: pd.DataFrame,
    k: int,
    rep: int,
    maxiter: int,
    minit_maxiter: int,
    device: str,
    dtype: str,
    seed: int,
) -> dict:
    started = time.perf_counter()
    minit = multlcmm(
        df,
        FORMULA,
        subject="ID",
        ng=1,
        random="~ 1",
        link=["linear", "linear", "linear", "linear"],
        rep=1,
        maxiter=minit_maxiter,
        device=device,
        dtype=dtype,
        seed=seed,
        verbose=False,
    )
    fit = multlcmm(
        df,
        FORMULA,
        subject="ID",
        ng=k,
        random="~ 1",
        link=["linear", "linear", "linear", "linear"],
        B=minit,
        rep=rep,
        maxiter=maxiter,
        device=device,
        dtype=dtype,
        seed=seed,
        verbose=False,
    )
    elapsed = time.perf_counter() - started
    assigned = np.asarray(fit.assigned_class)
    class_counts = {str(cls + 1): int((assigned == cls).sum()) for cls in range(k)}
    return {
        "K": k,
        "n_subjects": int(fit.n_subjects),
        "n_obs": int(fit.n_obs),
        "rep": rep,
        "maxiter": maxiter,
        "minit_maxiter": minit_maxiter,
        "device": device,
        "dtype": dtype,
        "seed": seed,
        "elapsed_sec": elapsed,
        "loglik": float(fit.loglik),
        "AIC": float(fit.AIC),
        "BIC": float(fit.BIC),
        "conv": int(fit.conv),
        "niter": int(fit.niter),
        "avg_postprob": float(fit.avg_postprob),
        "min_class_count": int(min(class_counts.values())) if class_counts else 0,
        "class_counts": class_counts,
        "rep_logliks": [float(x) for x in fit.rep_logliks],
        "optimization_notes": fit.optimization_notes,
        "fit": fit,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=INPUT)
    parser.add_argument("--output-root", type=Path, default=OUTPUT_ROOT)
    parser.add_argument("--k-values", default="2,3,4,5")
    parser.add_argument("--rep", type=int, default=20)
    parser.add_argument("--maxiter", type=int, default=50)
    parser.add_argument("--minit-maxiter", type=int, default=80)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", default="float64")
    parser.add_argument("--subjects", type=int, default=0, help="Optional subset for smoke tests; 0 means full input")
    parser.add_argument("--seed", type=int, default=20260703)
    parser.add_argument("--write-posteriors", action="store_true", help="Writes patient-level posterior probabilities under outputs/")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--log-file", type=Path, default=None)
    args = parser.parse_args()

    k_values = parse_k_values(args.k_values)
    args.output_root.mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    if args.log_file is None:
        safe_name = args.output_root.name or "fastlcmm_grid"
        args.log_file = LOG_DIR / f"{safe_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
    plan = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "input": str(args.input),
        "output_root": str(args.output_root),
        "formula": FORMULA,
        "k_values": k_values,
        "rep": args.rep,
        "maxiter": args.maxiter,
        "minit_maxiter": args.minit_maxiter,
        "device": args.device,
        "dtype": args.dtype,
        "seed": args.seed,
        "subjects": args.subjects,
        "write_posteriors": args.write_posteriors,
        "log_file": str(args.log_file),
    }
    (args.output_root / "grid_plan.json").write_text(json.dumps(plan, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    if args.dry_run:
        log_line(args.log_file, "Dry run plan written")
        print(json.dumps(plan, indent=2, ensure_ascii=False))
        return

    if not args.input.exists():
        raise FileNotFoundError(args.input)
    df = load_input(args.input, args.subjects if args.subjects > 0 else None, args.seed)
    summaries = []
    total_started = time.perf_counter()
    for k in k_values:
        log_line(args.log_file, f"Fitting K={k} rep={args.rep} maxiter={args.maxiter} device={args.device} subjects={df['ID'].nunique()} rows={df.shape[0]}")
        result = fit_one(
            df, k, args.rep, args.maxiter, args.minit_maxiter,
            args.device, args.dtype, args.seed,
        )
        fit = result.pop("fit")
        summaries.append(result)
        model_dir = args.output_root / f"K{k}"
        model_dir.mkdir(parents=True, exist_ok=True)
        (model_dir / "summary.json").write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        if args.write_posteriors and fit.pprob is not None:
            fit.pprob.to_parquet(model_dir / "posterior_probabilities.parquet", index=False)
        log_line(args.log_file, f"Finished K={k}: BIC={result['BIC']:.3f}, AIC={result['AIC']:.3f}, loglik={result['loglik']:.3f}, conv={result['conv']}, avg_postprob={result['avg_postprob']:.4f}, elapsed={result['elapsed_sec']:.1f}s")
    flat = []
    for row in summaries:
        flat_row = {k: v for k, v in row.items() if k not in {"class_counts", "rep_logliks", "optimization_notes"}}
        flat_row["class_counts_json"] = json.dumps(row["class_counts"], ensure_ascii=False)
        flat_row["rep_logliks_json"] = json.dumps(row["rep_logliks"], ensure_ascii=False)
        flat_row["optimization_notes_json"] = json.dumps(row["optimization_notes"], ensure_ascii=False)
        flat.append(flat_row)
    pd.DataFrame(flat).to_csv(args.output_root / "grid_summary.csv", index=False)
    run_summary = {
        "finished_at": datetime.now().isoformat(timespec="seconds"),
        "total_elapsed_sec": time.perf_counter() - total_started,
        "rows": int(df.shape[0]),
        "subjects": int(df["ID"].nunique()),
        "output_root": str(args.output_root),
        "log_file": str(args.log_file),
    }
    (args.output_root / "run_summary.json").write_text(json.dumps(run_summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    log_line(args.log_file, f"Wrote {args.output_root}")


if __name__ == "__main__":
    main()
