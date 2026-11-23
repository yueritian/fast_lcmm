from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def classify(row: pd.Series) -> tuple[str, str]:
    classification_match = (
        float(row["r_vs_fast_ARI"]) == 1.0
        and float(row["r_vs_fast_aligned"]) == 1.0
    )
    if row["method"] == "mult_linear_thresholds":
        return (
            "classification_bounded_only",
            "classification agrees; ordinal multivariate likelihood comparison remains bounded",
        )
    strict = (
        classification_match
        and int(row["fast_conv"]) == 1
        and int(row["r_conv"]) == 1
        and abs(float(row["BIC_diff_fast_minus_R"])) <= 1.0
    )
    if strict:
        return "strict_pass", "classification and BIC agree under converged matched fits"
    if classification_match:
        return (
            "classification_pass_optimization_review",
            "classification agrees; convergence or likelihood basin requires qualification",
        )
    return "classification_review", "R and FastLCMM classifications require review"


def main() -> int:
    parser = argparse.ArgumentParser(description="Combine current K2 R-reference comparisons.")
    parser.add_argument("--single", required=True)
    parser.add_argument("--multi", required=True)
    parser.add_argument("--thresholds", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--scale", default="n50_t24")
    args = parser.parse_args()

    frames = []
    for family, path in [
        ("single", args.single),
        ("multi", args.multi),
        ("multi_thresholds_bounded", args.thresholds),
    ]:
        frame = pd.read_csv(path)
        frame.insert(0, "suite", family)
        frames.append(frame)
    source = pd.concat(frames, ignore_index=True)

    rows = []
    for _, row in source.iterrows():
        status, note = classify(row)
        rows.append({
            "suite": row["suite"],
            "scale": args.scale,
            "method": row["method"],
            "k": int(row["K"]),
            "fast_conv": int(row["fast_conv"]),
            "r_conv": int(row["r_conv"]),
            "r_ari": float(row["r_vs_fast_ARI"]),
            "r_aligned": float(row["r_vs_fast_aligned"]),
            "BIC_diff_fast_minus_R": float(row["BIC_diff_fast_minus_R"]),
            "fast_BIC": float(row["fast_BIC"]),
            "r_BIC": float(row["r_BIC"]),
            "fast_time_sec": float(row["fast_time_sec"]),
            "r_time_sec": float(row["r_time_sec"]),
            "speedup_fast_vs_R": float(row["speedup_fast_vs_R"]),
            "status": status,
            "status_note": note,
        })

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    result = pd.DataFrame(rows)
    result.to_csv(out, index=False)
    print(result.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
