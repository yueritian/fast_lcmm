from __future__ import annotations

import argparse
import json
from itertools import permutations
from pathlib import Path

import numpy as np
import pandas as pd


def _adjusted_rand_index(labels_true: np.ndarray, labels_pred: np.ndarray) -> float:
    true_values, true_inverse = np.unique(labels_true, return_inverse=True)
    pred_values, pred_inverse = np.unique(labels_pred, return_inverse=True)
    contingency = np.zeros((len(true_values), len(pred_values)), dtype=np.int64)
    np.add.at(contingency, (true_inverse, pred_inverse), 1)

    def choose2(values: np.ndarray) -> float:
        values = values.astype(np.float64)
        return float(np.sum(values * (values - 1.0) / 2.0))

    n = int(contingency.sum())
    if n < 2:
        return 1.0
    sum_cells = choose2(contingency)
    sum_rows = choose2(contingency.sum(axis=1))
    sum_cols = choose2(contingency.sum(axis=0))
    total_pairs = n * (n - 1.0) / 2.0
    expected = sum_rows * sum_cols / total_pairs
    maximum = 0.5 * (sum_rows + sum_cols)
    denominator = maximum - expected
    return 1.0 if abs(denominator) < 1e-15 else (sum_cells - expected) / denominator


def _aligned_rate(reference: np.ndarray, candidate: np.ndarray) -> float:
    labels_ref = sorted(np.unique(reference).tolist())
    labels_cand = sorted(np.unique(candidate).tolist())
    if len(labels_ref) != len(labels_cand) or len(labels_cand) > 8:
        return float("nan")
    best = 0.0
    for perm in permutations(labels_ref):
        mapping = dict(zip(labels_cand, perm))
        mapped = np.asarray([mapping[x] for x in candidate])
        best = max(best, float(np.mean(mapped == reference)))
    return best


def _truth_lookup(report_dir: Path, data_root: Path) -> pd.Series | None:
    data_path = data_root / f"{report_dir.name}.csv"
    if not data_path.exists():
        return None
    data = pd.read_csv(data_path, usecols=["ID", "generated_class"])
    counts = data.groupby("ID")["generated_class"].nunique()
    if int(counts.max()) != 1:
        raise ValueError(f"generated_class varies within subject in {data_path}")
    return data.groupby("ID")["generated_class"].first()


def _recompute_metrics(
    report_dir: Path,
    data_root: Path,
    fit_k: int,
    true_k: int | None,
) -> tuple[float | None, float | None, bool]:
    classes_path = report_dir / f"K{fit_k}_classes.csv"
    truth_lookup = _truth_lookup(report_dir, data_root)
    if truth_lookup is None or not classes_path.exists():
        return None, None, False
    classes = pd.read_csv(classes_path, usecols=["ID", "fast_class"])
    truth = truth_lookup.reindex(classes["ID"])
    if truth.isna().any():
        raise ValueError(f"missing truth labels for class output in {classes_path}")
    reference = truth.to_numpy(dtype=int)
    candidate = classes["fast_class"].to_numpy(dtype=int)
    ari = _adjusted_rand_index(reference, candidate)
    aligned = _aligned_rate(reference, candidate) if fit_k == true_k else float("nan")
    return float(ari), float(aligned), True


def _load_metadata(report_dir: Path, data_root: Path) -> dict:
    candidates = [data_root / f"{report_dir.name}_metadata.json"]
    for path in candidates:
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8"))
    return {}


def _infer_true_k(name: str, metadata: dict) -> int | None:
    if "classes" in metadata:
        return int(metadata["classes"])
    for part in name.split("_"):
        if part.startswith("k") and part[1:].isdigit():
            return int(part[1:])
    return None


def _infer_scenario(name: str, metadata: dict) -> str:
    if "scenario" in metadata:
        return str(metadata["scenario"])
    if name.startswith("clean_"):
        return "clean"
    return "clinical_like"


def collect(report_root: Path, data_root: Path, pattern: str) -> pd.DataFrame:
    rows = []
    for report_dir in sorted(report_root.glob(pattern)):
        summary_path = report_dir / "truth_recovery_summary.csv"
        if not summary_path.exists():
            continue
        metadata = _load_metadata(report_dir, data_root)
        true_k = _infer_true_k(report_dir.name, metadata)
        scenario = _infer_scenario(report_dir.name, metadata)
        df = pd.read_csv(summary_path)
        for _, item in df.iterrows():
            fit_k = int(item["K"])
            ari, aligned, recomputed = _recompute_metrics(
                report_dir, data_root, fit_k, true_k
            )
            rows.append({
                "scenario": scenario,
                "dataset": report_dir.name,
                "true_K": true_k,
                "fit_K": fit_k,
                "BIC": float(item["BIC"]),
                "loglik": float(item["loglik"]),
                "conv": int(item["conv"]),
                "niter": int(item["niter"]),
                "avg_pp": float(item["avg_postprob"]),
                "class_counts": item["class_counts"],
                "ARI": float(item["truth_ari"]) if ari is None else ari,
                "aligned": float(item["truth_aligned"]) if aligned is None else aligned,
                "truth_metrics_recomputed_by_ID": recomputed,
                "elapsed_sec": float(item["elapsed_sec"]),
                "start": item["effective_start_strategies"],
                "seed": int(item["seed"]),
                "subjects": int(item["subjects"]),
                "rows": int(item["rows"]),
                "markers": int(item["markers"]),
                "rep": int(item["rep"]),
                "maxiter": int(item["maxiter"]),
                "minit_maxiter": int(item["minit_maxiter"]),
            })
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    out["delta_BIC_vs_min"] = out.groupby("dataset")["BIC"].transform(lambda col: col - col.min())
    out["BIC_selected"] = out["delta_BIC_vs_min"].abs() < 1e-8
    if "true_K" in out.columns:
        out["is_true_K"] = out["fit_K"] == out["true_K"]
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="Summarize FastLCMM truth-recovery outputs.")
    parser.add_argument("--report-root", required=True)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--pattern", default="*")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    table = collect(Path(args.report_root), Path(args.data_root), args.pattern)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out, index=False)
    if table.empty:
        print("no truth_recovery_summary.csv files found")
        return 0
    print(table.to_string(index=False))
    print("\nBIC selected:")
    print(
        table.loc[table["BIC_selected"], [
            "scenario",
            "dataset",
            "true_K",
            "fit_K",
            "BIC",
            "ARI",
            "aligned",
            "class_counts",
        ]].to_string(index=False)
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
