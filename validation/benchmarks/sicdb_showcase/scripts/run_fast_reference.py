"""Run FastLCMM on fixed reference subsets or the full primary input."""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from fast_lcmm import multlcmm

ROOT = Path(__file__).resolve().parents[1]
LOG_DIR = ROOT / "logs"
OUTCOME_SETS = {
    "core2": ["log_lactate", "log_creatinine"],
    "core3": ["log_lactate", "log_creatinine", "neg_platelets"],
    "core3_platelets": ["log_lactate", "log_creatinine", "neg_platelets"],
    "core3_pf": ["log_lactate", "log_creatinine", "neg_pf_ratio"],
    "core4": ["log_lactate", "log_creatinine", "neg_platelets", "neg_pf_ratio"],
}
TIME_SPECS = {
    "linear": "Time01",
    "quadratic": "Time01 + I(Time01^2)",
}


def parse_k_values(raw: str) -> list[int]:
    return [int(x.strip()) for x in raw.split(",") if x.strip()]


def is_r_like_start(raw: str | None) -> bool:
    if not raw:
        return False
    aliases = {"lcmm_gridsearch_like", "gridsearch_like", "r_gridsearch_like"}
    return any(x.strip().lower() in aliases for x in raw.split(",") if x.strip())


def log_line(log_path: Path, message: str) -> None:
    line = f"[{datetime.now().isoformat(timespec='seconds')}] {message}"
    print(line, flush=True)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--subset", choices=["50", "100", "300", "full"], required=True)
    parser.add_argument("--k-values", default="2")
    parser.add_argument("--rep", type=int, default=5)
    parser.add_argument("--maxiter", type=int, default=10)
    parser.add_argument("--minit-maxiter", type=int, default=80)
    parser.add_argument("--no-minit", action="store_true")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", choices=["auto", "float32", "float64"], default="auto")
    parser.add_argument("--seed", type=int, default=917)
    parser.add_argument("--outcome-set", choices=sorted(OUTCOME_SETS), default="core4")
    parser.add_argument("--time-spec", choices=sorted(TIME_SPECS), default="quadratic")
    parser.add_argument("--start-strategies", default=None)
    parser.add_argument("--run-label", default="")
    args = parser.parse_args()
    run_dtype = "float64" if args.dtype == "auto" and is_r_like_start(args.start_strategies) else args.dtype
    file_prefix = "fast" if not args.run_label else f"fast_{args.run_label}"

    outcomes = OUTCOME_SETS[args.outcome_set]
    formula = f"{' + '.join(outcomes)} ~ {TIME_SPECS[args.time_spec]}"
    subset_label = "full" if args.subset == "full" else f"n{args.subset}"
    output_suffix = (
        f"reference_{subset_label}"
        if args.outcome_set == "core4" and args.time_spec == "quadratic"
        else f"reference_{subset_label}_{args.outcome_set}_{args.time_spec}"
    )
    input_path = (
        ROOT / "input" / "fastlcmm_primary_0_72h_min12.parquet"
        if args.subset == "full"
        else ROOT / "input" / f"reference_subset_n{args.subset}.csv"
    )
    output_root = ROOT / "outputs" / output_suffix
    output_root.mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    log_path = LOG_DIR / f"reference_fast_n{args.subset}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
    df = pd.read_parquet(input_path) if input_path.suffix == ".parquet" else pd.read_csv(input_path)
    df["Time01"] = df["Time"] / 72.0
    for col in outcomes:
        sd = df[col].std(ddof=1)
        if sd and sd > 0:
            df[col] = (df[col] - df[col].mean()) / sd
    minit_fit = None
    if not args.no_minit:
        log_line(log_path, f"FastLCMM minit start n={args.subset} outcome_set={args.outcome_set} time_spec={args.time_spec} minit_maxiter={args.minit_maxiter} device={args.device} dtype={run_dtype} seed={args.seed} rows={len(df)} subjects={df['ID'].nunique()}")
        minit_started = time.perf_counter()
        minit_fit = multlcmm(
            df,
            formula,
            subject="ID",
            ng=1,
            random="~ 1",
            link=["linear"] * len(outcomes),
            rep=1,
            maxiter=args.minit_maxiter,
            device=args.device,
            dtype=run_dtype,
            seed=args.seed,
            verbose=False,
        )
        minit_elapsed = time.perf_counter() - minit_started
        minit_summary = {
            "engine": "FastLCMM",
            "subset": args.subset,
            "outcome_set": args.outcome_set,
            "time_spec": args.time_spec,
            "K": 1,
            "rows": int(len(df)),
            "subjects": int(df["ID"].nunique()),
            "rep": 1,
            "maxiter": args.minit_maxiter,
            "device": args.device,
            "requested_dtype": args.dtype,
            "dtype": run_dtype,
            "seed": args.seed,
            "elapsed_sec": minit_elapsed,
            "loglik": float(minit_fit.loglik),
            "AIC": float(minit_fit.AIC),
            "BIC": float(minit_fit.BIC),
            "conv": int(minit_fit.conv),
            "niter": int(minit_fit.niter),
            "avg_postprob": float(minit_fit.avg_postprob),
            "optimization_notes": getattr(minit_fit, "optimization_notes", {}),
        }
        (output_root / f"{file_prefix}_minit_summary.json").write_text(json.dumps(minit_summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        log_line(log_path, f"FastLCMM minit finish n={args.subset}: BIC={minit_summary['BIC']:.3f}, conv={minit_summary['conv']}, elapsed={minit_elapsed:.1f}s")
    summaries = []
    for k in parse_k_values(args.k_values):
        model_dir = output_root / f"K{k}"
        model_dir.mkdir(parents=True, exist_ok=True)
        log_line(log_path, f"FastLCMM start n={args.subset} K={k} rep={args.rep} maxiter={args.maxiter} device={args.device} dtype={run_dtype} seed={args.seed} outcome_set={args.outcome_set} time_spec={args.time_spec} rows={len(df)} subjects={df['ID'].nunique()}")
        started = time.perf_counter()
        fit = multlcmm(
            df,
            formula,
            subject="ID",
            ng=k,
            random="~ 1",
            link=["linear"] * len(outcomes),
            rep=args.rep,
            maxiter=args.maxiter,
            B=minit_fit,
            start_strategies=args.start_strategies,
            device=args.device,
            dtype=run_dtype,
            seed=args.seed,
            verbose=False,
        )
        elapsed = time.perf_counter() - started
        assigned = np.asarray(fit.assigned_class)
        class_counts = {str(cls + 1): int((assigned == cls).sum()) for cls in range(k)}
        summary = {
            "engine": "FastLCMM",
            "subset": args.subset,
            "outcome_set": args.outcome_set,
            "time_spec": args.time_spec,
            "K": k,
            "rows": int(len(df)),
            "subjects": int(df["ID"].nunique()),
            "rep": args.rep,
            "maxiter": args.maxiter,
            "minit_maxiter": args.minit_maxiter if minit_fit is not None else None,
            "used_minit": minit_fit is not None,
            "requested_start_strategies": args.start_strategies or "default",
            "effective_start_strategies": getattr(fit, "start_strategy", ""),
            "device": args.device,
            "requested_dtype": args.dtype,
            "dtype": run_dtype,
            "seed": args.seed,
            "elapsed_sec": elapsed,
            "loglik": float(fit.loglik),
            "AIC": float(fit.AIC),
            "BIC": float(fit.BIC),
            "conv": int(fit.conv),
            "niter": int(fit.niter),
            "avg_postprob": float(fit.avg_postprob),
            "class_counts": class_counts,
            "rep_logliks": [float(x) for x in fit.rep_logliks],
            "optimization_notes": getattr(fit, "optimization_notes", {}),
        }
        (model_dir / f"{file_prefix}_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        pd.DataFrame(fit.rep_diagnostics).to_csv(model_dir / f"{file_prefix}_rep_diagnostics.csv", index=False)
        pd.DataFrame({"ID": fit.subject_ids, "fast_class": assigned + 1}).to_csv(model_dir / f"{file_prefix}_classes.csv", index=False)
        summaries.append(summary)
        log_line(log_path, f"FastLCMM finish n={args.subset} K={k}: BIC={summary['BIC']:.3f}, elapsed={elapsed:.1f}s")
    pd.DataFrame([{k: v for k, v in row.items() if k not in {"class_counts", "rep_logliks", "optimization_notes"}} for row in summaries]).to_csv(output_root / f"{file_prefix}_summary.csv", index=False)


if __name__ == "__main__":
    main()

