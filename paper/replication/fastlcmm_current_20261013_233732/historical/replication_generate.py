"""Recreate public synthetic inputs and compare base columns; no fitting."""
import argparse
import json
from pathlib import Path
import runpy
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent


def verify(frame, stored):
    if len(frame) != len(stored) or not set(frame.columns).issubset(stored.columns):
        return {"base_columns_match": False, "same_shape": False}
    left, right = frame.sort_values(["ID", "Time"]), stored.sort_values(["ID", "Time"])
    keys = np.array_equal(left[["ID", "Time"]].to_numpy(), right[["ID", "Time"]].to_numpy())
    a, b = left.to_numpy(dtype=float), right[frame.columns].to_numpy(dtype=float)
    return {"same_shape": True, "same_ID_Time": keys,
            "base_columns_match": keys and bool(np.allclose(a,b,atol=1e-12,rtol=1e-12)),
            "max_abs_difference": float(np.max(np.abs(a-b))),
            "regenerated_columns": frame.columns.tolist(),
            "extra_frozen_columns": [c for c in stored.columns if c not in frame.columns]}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    plan = json.loads((ROOT / "REPLICATION_PLAN.json").read_text(encoding="utf-8"))
    base = runpy.run_path(str(ROOT / "validation/benchmarks/generated_data/generate_paper_data_frozen.py"))
    truth = runpy.run_path(str(ROOT / "validation/benchmarks/simulation_truth_recovery/scripts/generate_truth_data.py"))
    cache, results = {}, []
    for entry in plan["public_cases"]:
        multi = entry["method"].startswith("mult_")
        key = (entry["N"],multi)
        if key not in cache:
            function = base["generate_multi_marker" if multi else "generate_single_marker"]
            cache[key] = function(entry["N"],24,.02,20260613+(97 if multi else 0),"moderate")
            cache[key].to_csv(args.out / f"n{entry['N']}_{'multi' if multi else 'single'}.csv",index=False)
        results.append({"name":entry["name"],**verify(cache[key],pd.read_csv(ROOT / entry["directory"] / "input.csv"))})
    for entry in plan["truth_cases"]:
        m = json.loads((ROOT / entry["directory"] / "generation_metadata.json").read_text(encoding="utf-8"))
        frame = truth["generate_truth_data"](m["subjects"],m["timepoints"],m["classes"],m["markers"],
            m["separation"],m["scenario"],m["missing_rate"],m["seed"])
        frame.to_csv(args.out / (entry["name"] + ".csv"),index=False)
        results.append({"name":entry["name"],**verify(frame,pd.read_csv(ROOT / entry["directory"] / "input.csv"))})
    report = {"all_base_inputs_match": all(r["base_columns_match"] for r in results),
        "results":results,"model_jobs":0,"R_jobs":0,
        "scope":"Generation base columns at 1e-12; cached R-derived preparation columns and CSV bytes are not compared. Analysis drivers recreate required transformed columns."}
    (args.out / "GENERATION_REPORT.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(json.dumps({"all_base_inputs_match":report["all_base_inputs_match"],"case_count":len(results)}))
    return 0 if report["all_base_inputs_match"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
