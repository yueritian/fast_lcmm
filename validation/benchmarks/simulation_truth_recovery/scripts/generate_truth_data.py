from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


SEPARATION = {
    "easy": 1.35,
    "moderate": 1.00,
    "hard": 0.65,
}

SCENARIOS = {
    "clean": {
        "separation_multiplier": 1.45,
        "subject_shift_sd": 0.18,
        "subject_slope_sd": 0.06,
        "marker_sd_multiplier": 0.55,
        "covariate_effect_multiplier": 0.35,
    },
    "clinical_like": {
        "separation_multiplier": 1.00,
        "subject_shift_sd": 0.45,
        "subject_slope_sd": 0.20,
        "marker_sd_multiplier": 1.00,
        "covariate_effect_multiplier": 1.00,
    },
}


CLASS_PROPORTIONS = {
    2: [0.55, 0.45],
    3: [0.45, 0.35, 0.20],
    4: [0.35, 0.30, 0.20, 0.15],
    5: [0.30, 0.25, 0.20, 0.15, 0.10],
}


BASE_COEFFICIENTS = np.asarray(
    [
        [0.00, 0.00, 0.00],
        [1.20, -1.30, 0.75],
        [-0.95, 1.10, -0.55],
        [0.65, 0.25, 1.10],
        [-1.25, -0.35, -0.85],
    ],
    dtype=float,
)


MARKER_LOADINGS = np.asarray(
    [
        [1.00, 0.00],
        [0.78, 0.32],
        [1.12, -0.28],
        [0.58, 0.52],
    ],
    dtype=float,
)


def _class_assignments(n_subjects: int, n_classes: int, rng: np.random.Generator) -> np.ndarray:
    proportions = np.asarray(CLASS_PROPORTIONS[n_classes], dtype=float)
    counts = np.floor(proportions * n_subjects).astype(int)
    counts[-1] = n_subjects - int(counts[:-1].sum())
    while counts.min() <= 0:
        counts[np.argmax(counts)] -= 1
        counts[np.argmin(counts)] += 1
    labels = np.concatenate([np.full(count, idx + 1, dtype=int) for idx, count in enumerate(counts)])
    rng.shuffle(labels)
    return labels


def _latent_mean(class_id: int, time01: float, separation: float) -> float:
    beta = BASE_COEFFICIENTS[class_id - 1] * separation
    x = np.asarray([1.0, time01, time01 * time01], dtype=float)
    return float(beta @ x)


def generate_truth_data(
    n_subjects: int,
    n_timepoints: int,
    n_classes: int,
    n_markers: int,
    separation: str,
    scenario: str,
    missing_rate: float,
    seed: int,
) -> pd.DataFrame:
    if n_classes not in CLASS_PROPORTIONS:
        raise ValueError("n_classes must be one of 2, 3, 4, or 5")
    if n_markers not in {1, 2, 4}:
        raise ValueError("n_markers must be one of 1, 2, or 4")
    if separation not in SEPARATION:
        raise ValueError(f"unknown separation: {separation}")
    if scenario not in SCENARIOS:
        raise ValueError(f"unknown scenario: {scenario}")

    rng = np.random.default_rng(seed)
    scenario_spec = SCENARIOS[scenario]
    sep = SEPARATION[separation] * scenario_spec["separation_multiplier"]
    labels = _class_assignments(n_subjects, n_classes, rng)
    grid = np.linspace(0.0, 1.0, n_timepoints)
    rows: list[dict] = []

    for subject_id, class_id in enumerate(labels, start=1):
        subject_shift = float(rng.normal(0.0, scenario_spec["subject_shift_sd"]))
        subject_slope = float(rng.normal(0.0, scenario_spec["subject_slope_sd"]))
        x1 = int(rng.binomial(1, 0.50))
        x2 = int(rng.binomial(1, 0.45))
        keep = rng.random(n_timepoints) >= missing_rate
        if keep.sum() < min(4, n_timepoints):
            keep[: min(4, n_timepoints)] = True
        for time01 in grid[keep]:
            latent = (
                _latent_mean(int(class_id), float(time01), sep)
                + subject_shift
                + subject_slope * float(time01)
            )
            row = {
                "ID": subject_id,
                "Time": round(float(time01), 8),
                "X1": x1,
                "X2": x2,
                "generated_class": int(class_id),
            }
            for marker_idx in range(n_markers):
                loading, drift = MARKER_LOADINGS[marker_idx]
                cov_effect = scenario_spec["covariate_effect_multiplier"] * (1.2 * x1 - 0.8 * x2)
                marker_mean = 70.0 + 8.0 * loading * latent + 4.0 * drift * time01 + cov_effect
                marker_sd = scenario_spec["marker_sd_multiplier"] * (2.2 + 0.35 * marker_idx)
                row[f"Y{marker_idx + 1}"] = round(float(rng.normal(marker_mean, marker_sd)), 6)
            if n_markers == 1:
                row["Y"] = row["Y1"]
            rows.append(row)
    return pd.DataFrame(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate LCMM truth-recovery validation data.")
    parser.add_argument("--subjects", type=int, default=300)
    parser.add_argument("--timepoints", type=int, default=12)
    parser.add_argument("--classes", type=int, choices=[2, 3, 4, 5], default=3)
    parser.add_argument("--markers", type=int, choices=[1, 2, 4], default=4)
    parser.add_argument("--separation", choices=sorted(SEPARATION), default="moderate")
    parser.add_argument("--scenario", choices=sorted(SCENARIOS), default="clinical_like")
    parser.add_argument("--missing-rate", type=float, default=0.02)
    parser.add_argument("--seed", type=int, default=20260709)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df = generate_truth_data(
        n_subjects=args.subjects,
        n_timepoints=args.timepoints,
        n_classes=args.classes,
        n_markers=args.markers,
        separation=args.separation,
        scenario=args.scenario,
        missing_rate=args.missing_rate,
        seed=args.seed,
    )
    df.to_csv(out, index=False)
    metadata = {
        "subjects": int(args.subjects),
        "timepoints": int(args.timepoints),
        "classes": int(args.classes),
        "markers": int(args.markers),
        "separation": args.separation,
        "scenario": args.scenario,
        "scenario_parameters": SCENARIOS[args.scenario],
        "missing_rate": float(args.missing_rate),
        "seed": int(args.seed),
        "rows": int(len(df)),
        "class_counts": {
            str(k): int(v)
            for k, v in df.groupby("ID")["generated_class"].first().value_counts().sort_index().items()
        },
        "columns": list(df.columns),
        "note": "generated_class is simulation metadata and must be dropped before model fitting.",
    }
    out.with_name(out.stem + "_metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"wrote {out} rows={len(df)} subjects={df['ID'].nunique()} classes={args.classes} markers={args.markers}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
