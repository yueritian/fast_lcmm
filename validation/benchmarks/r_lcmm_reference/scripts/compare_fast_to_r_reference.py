from __future__ import annotations

import argparse
from itertools import permutations
from pathlib import Path

import numpy as np
import pandas as pd


def adjusted_rand_index(labels_a: np.ndarray, labels_b: np.ndarray) -> float:
    table = pd.crosstab(pd.Series(labels_a), pd.Series(labels_b)).to_numpy(dtype=np.int64)
    choose2 = lambda x: x * (x - 1) // 2
    sum_cells = float(choose2(table).sum())
    sum_rows = float(choose2(table.sum(axis=1)).sum())
    sum_cols = float(choose2(table.sum(axis=0)).sum())
    total = float(choose2(table.sum()))
    if total == 0:
        return 1.0
    expected = sum_rows * sum_cols / total
    maximum = 0.5 * (sum_rows + sum_cols)
    return 1.0 if maximum == expected else (sum_cells - expected) / (maximum - expected)


def aligned_accuracy(reference: np.ndarray, candidate: np.ndarray) -> float:
    ref_labels = sorted(np.unique(reference).tolist())
    cand_labels = sorted(np.unique(candidate).tolist())
    if len(ref_labels) != len(cand_labels) or len(cand_labels) > 8:
        return float("nan")
    best = 0.0
    for perm in permutations(ref_labels):
        mapping = dict(zip(cand_labels, perm))
        mapped = np.asarray([mapping[value] for value in candidate])
        best = max(best, float(np.mean(mapped == reference)))
    return best


def load_fast_summary(root: Path) -> pd.DataFrame:
    comparison = root / "comparison_summary.csv"
    if comparison.exists():
        return pd.read_csv(comparison)
    stats = pd.read_csv(root / "fit_statistics_summary.csv")
    runtime = pd.read_csv(root / "runtime_summary.csv")
    return stats.merge(runtime, on=["method", "ng"], how="left")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Compare FastLCMM outputs with matched R lcmm reference outputs."
    )
    parser.add_argument("--fast-root", required=True)
    parser.add_argument("--r-root", required=True)
    parser.add_argument("--methods", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    fast_root = Path(args.fast_root)
    r_root = Path(args.r_root)
    methods = [item.strip() for item in args.methods.split(",") if item.strip()]
    fast_summary = load_fast_summary(fast_root).set_index("method")
    rows = []

    for method in methods:
        fast_row = fast_summary.loc[method]
        r_dir = r_root / method
        r_summary = pd.read_csv(r_dir / "r_summary.csv")
        r_match = r_summary.loc[r_summary["method"] == method]
        if r_match.empty:
            raise ValueError(f"R summary has no row for {method}: {r_dir}")
        r_row = r_match.iloc[0]

        fast_pp = pd.read_csv(fast_root / f"{method}_fast_postprob.csv")
        r_pp = pd.read_csv(r_dir / f"{method}_r_postprob.csv")
        fast_id = "subject_id" if "subject_id" in fast_pp.columns else "ID"
        r_id = "subject_id" if "subject_id" in r_pp.columns else "ID"
        joined = r_pp[[r_id, "class"]].merge(
            fast_pp[[fast_id, "class"]], left_on=r_id, right_on=fast_id,
            suffixes=("_r", "_fast"), validate="one_to_one"
        )
        r_class = joined["class_r"].to_numpy(dtype=int)
        fast_class = joined["class_fast"].to_numpy(dtype=int)

        fast_bic = float(fast_row["fast_BIC"])
        fast_time = float(fast_row["fast_time_sec"])
        r_bic = float(r_row["BIC"])
        r_time_col = "time_sec" if "time_sec" in r_row.index else "runtime_sec"
        r_time = float(r_row[r_time_col])
        rows.append({
            "method": method,
            "K": int(fast_row["ng"]),
            "fast_conv": int(fast_row["fast_conv"]),
            "r_conv": int(r_row["conv"]),
            "r_vs_fast_ARI": adjusted_rand_index(r_class, fast_class),
            "r_vs_fast_aligned": aligned_accuracy(r_class, fast_class),
            "fast_BIC": fast_bic,
            "r_BIC": r_bic,
            "BIC_diff_fast_minus_R": fast_bic - r_bic,
            "fast_time_sec": fast_time,
            "r_time_sec": r_time,
            "speedup_fast_vs_R": r_time / fast_time,
        })

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    result = pd.DataFrame(rows)
    result.to_csv(out, index=False)
    print(result.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
