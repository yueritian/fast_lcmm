from __future__ import annotations

import argparse
import re
from pathlib import Path

import pandas as pd


def _markdown(table: pd.DataFrame) -> str:
    columns = [str(column) for column in table.columns]
    lines = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join("---" for _ in columns) + " |",
    ]
    for row in table.itertuples(index=False, name=None):
        values = ["" if pd.isna(value) else str(value) for value in row]
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def collect(root: Path) -> pd.DataFrame:
    rows = []
    for summary_path in sorted(root.glob("*_k*/comparison_summary.csv")):
        match = re.fullmatch(r"(single|multi)_k(\d+)(?:_.+)?", summary_path.parent.name)
        if match is None:
            continue
        family, k_raw = match.groups()
        table = pd.read_csv(summary_path)
        for _, item in table.iterrows():
            rows.append({
                "family": family,
                "method": item["method"],
                "true_K": int(k_raw),
                "fit_K": int(item["ng"]),
                "conv": int(item["fast_conv"]),
                "loglik": float(item["fast_loglik"]),
                "BIC": float(item["fast_BIC"]),
                "ARI": float(item["generated_ari"]),
                "aligned": float(item["generated_aligned"]),
                "elapsed_sec": float(item["fast_time_sec"]),
                "source": str(summary_path),
                "source_mtime_ns": summary_path.stat().st_mtime_ns,
            })
    table = pd.DataFrame(rows)
    if table.empty:
        return table
    # Protocol-suffixed reruns are valid replacements, not extra model cells.
    # Select the latest machine output for each fitted model and retain its path.
    table = (
        table.sort_values("source_mtime_ns")
        .drop_duplicates(["family", "method", "true_K", "fit_K"], keep="last")
        .drop(columns="source_mtime_ns")
    )
    return table


def main() -> int:
    parser = argparse.ArgumentParser(description="Summarize the true-K model-family validation.")
    parser.add_argument("--root", required=True)
    parser.add_argument("--csv-out", required=True)
    parser.add_argument("--md-out", required=True)
    args = parser.parse_args()

    table = collect(Path(args.root))
    if table.empty:
        raise ValueError("no single_k*/multi_k* comparison summaries found")
    table = table.sort_values(["true_K", "family", "method"]).reset_index(drop=True)
    csv_out = Path(args.csv_out)
    md_out = Path(args.md_out)
    csv_out.parent.mkdir(parents=True, exist_ok=True)
    md_out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(csv_out, index=False)

    compact = table[["true_K", "family", "method", "conv", "ARI", "aligned", "elapsed_sec"]].copy()
    for column in ["ARI", "aligned"]:
        compact[column] = compact[column].map(lambda value: f"{value:.3f}")
    compact["elapsed_sec"] = compact["elapsed_sec"].map(lambda value: f"{value:.1f}")
    convergence = (
        table.assign(converged=table["conv"].eq(1))
        .groupby(["true_K", "family"], as_index=False)
        .agg(models=("method", "size"), converged=("converged", "sum"))
    )
    convergence["converged/models"] = (
        convergence["converged"].astype(str) + "/" + convergence["models"].astype(str)
    )
    md_out.write_text(
        "# True-K model-family validation\n\n"
        "## Convergence\n\n"
        + _markdown(convergence[["true_K", "family", "converged/models"]])
        + "\n\n## Model-level results\n\n"
        + _markdown(compact)
        + "\n\nGenerated from comparison_summary.csv outputs; result values are not hard-coded.\n",
        encoding="utf-8",
    )
    print(convergence.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
