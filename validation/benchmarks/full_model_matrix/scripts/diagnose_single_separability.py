from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import adjusted_rand_score, accuracy_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def subject_features(data: pd.DataFrame, outcome_column: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rows: list[list[float]] = []
    labels: list[int] = []
    subject_ids: list[int] = []
    for subject_id, group in data.groupby("ID", sort=True):
        time = group["Time"].to_numpy(dtype=float)
        outcome = group[outcome_column].to_numpy(dtype=float)
        coefficients = np.polyfit(time, outcome, deg=2)
        fitted = np.polyval(coefficients, time)
        rows.append([
            *coefficients.tolist(),
            float(np.sqrt(np.mean((outcome - fitted) ** 2))),
            float(len(group)),
        ])
        labels.append(int(group["generated_class"].iloc[0]))
        subject_ids.append(int(subject_id))
    return np.asarray(rows), np.asarray(labels), np.asarray(subject_ids)


def diagnose(path: Path, folds: int, seed: int, outcome_column: str) -> dict[str, float | int | str]:
    data = pd.read_csv(path)
    required = {"ID", "Time", outcome_column, "generated_class"}
    missing = required.difference(data.columns)
    if missing:
        raise ValueError(f"{path} is missing columns: {sorted(missing)}")

    features, labels, _ = subject_features(data, outcome_column)
    minimum_class_size = int(pd.Series(labels).value_counts().min())
    n_splits = min(int(folds), minimum_class_size)
    if n_splits < 2:
        raise ValueError("each generated class must contain at least two subjects")

    classifier = make_pipeline(StandardScaler(), LinearDiscriminantAnalysis())
    splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    predicted = cross_val_predict(classifier, features, labels, cv=splitter)
    return {
        "dataset": path.stem,
        "subjects": int(len(labels)),
        "classes": int(np.unique(labels).size),
        "outcome": outcome_column,
        "folds": n_splits,
        "cv_accuracy": float(accuracy_score(labels, predicted)),
        "cv_ari": float(adjusted_rand_score(labels, predicted)),
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Estimate observable single-marker class separability without fitting FastLCMM."
    )
    parser.add_argument("inputs", nargs="+", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=20260719)
    parser.add_argument("--outcome", default="Y")
    args = parser.parse_args()

    rows = [diagnose(path, args.folds, args.seed, args.outcome) for path in args.inputs]
    result = pd.DataFrame(rows).sort_values(["classes", "dataset"])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.out, index=False)
    print(result.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
