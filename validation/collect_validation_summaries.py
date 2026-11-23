"""Collect layered FastLCMM validation summaries into one compact CSV.

The validation suite writes one directory per method and stores raw comparison
metrics in ``comparison_summary.csv`` plus human-facing layered interpretation
in ``validation_summary.csv``. This script recursively combines those files so
release notes, README tables, and supplementary materials can cite a single
auditable table.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import pandas as pd


ORDERED_COLUMNS = [
    "suite_type",
    "method",
    "K",
    "fast_BIC",
    "r_BIC",
    "BIC_diff_fast_minus_R",
    "fast_loglik",
    "r_loglik",
    "fast_conv",
    "r_conv",
    "r_ari",
    "r_aligned",
    "fast_time_sec",
    "r_time_sec",
    "speedup_fast_vs_R",
    "model_parity",
    "classification_parity",
    "likelihood_agreement",
    "optimization_status",
    "runtime_status",
    "path",
]


def _infer_k(path: Path) -> int | None:
    match = re.search(r"_k(\d+)_rep", str(path))
    return int(match.group(1)) if match else None


def _infer_suite_type(path: Path) -> str:
    text = str(path)
    if "multi_n" in text:
        return "multi"
    if "single_n" in text:
        return "single"
    return "unknown"


def collect(root: Path) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for comparison_path in sorted(root.rglob("comparison_summary.csv")):
        comparison = pd.read_csv(comparison_path)
        if comparison.empty:
            continue
        row = comparison.iloc[0].to_dict()
        validation_path = comparison_path.parent / "validation_summary.csv"
        if validation_path.exists():
            validation = pd.read_csv(validation_path)
            if not validation.empty:
                for key, value in validation.iloc[0].to_dict().items():
                    row.setdefault(key, value)
        row["suite_type"] = _infer_suite_type(comparison_path)
        row["method"] = comparison_path.parent.name
        row["K"] = _infer_k(comparison_path)
        row["path"] = str(comparison_path.parent)
        rows.append(row)
    if not rows:
        return pd.DataFrame(columns=ORDERED_COLUMNS)
    out = pd.DataFrame(rows)
    for col in ORDERED_COLUMNS:
        if col not in out.columns:
            out[col] = pd.NA
    return out[ORDERED_COLUMNS].sort_values(["suite_type", "method", "K"], na_position="last")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Validation output root to scan")
    parser.add_argument("--out", type=Path, help="Optional CSV path")
    args = parser.parse_args()

    table = collect(args.root)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        table.to_csv(args.out, index=False)
    else:
        print(table.to_csv(index=False), end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
