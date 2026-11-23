from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[3]

DIFFICULTY = {
    "separated": {
        "class2_shift": 1.0,
        "noise": 0.45,
        "random_effect": 0.45,
        "missing_rate_multiplier": 0.5,
        "trajectory_mode": "separated",
    },
    "easy": {"class2_shift": 1.25, "noise": 0.85, "random_effect": 0.80, "missing_rate_multiplier": 0.75},
    "moderate": {"class2_shift": 1.00, "noise": 1.00, "random_effect": 1.00, "missing_rate_multiplier": 1.00},
    "hard": {"class2_shift": 0.62, "noise": 1.35, "random_effect": 1.25, "missing_rate_multiplier": 1.25},
}

CLASS_PROPORTIONS = {
    2: [0.54, 0.46],
    3: [0.45, 0.35, 0.20],
    4: [0.35, 0.30, 0.20, 0.15],
    5: [0.30, 0.25, 0.20, 0.15, 0.10],
}

EXTRA_CLASS_COEFFICIENTS = {
    3: (-10.0, 12.0, -5.0),
    4: (7.0, 3.0, 8.0),
    5: (-14.0, -4.0, -7.0),
}

MULTI_CLASS_OFFSET = {1: -4.5, 2: 5.5, 3: -8.0, 4: 8.0, 5: 0.0}
MULTI_CLASS_SLOPE = {1: 4.0, 2: -3.0, 3: 2.0, 4: -5.0, 5: 6.0}
BETA_CLASS_OFFSET = {1: -0.35, 2: 0.55, 3: -0.70, 4: 0.75, 5: 0.05}
BETA_CLASS_SLOPE = {1: 0.45, 2: -0.25, 3: 0.30, 4: -0.50, 5: 0.60}
ORDINAL_CLASS_COEFFICIENTS = {
    1: (-3.0, 6.0, 0.0),
    2: (3.0, -6.0, 0.0),
    3: (2.0, -8.0, 8.0),
    4: (-2.0, 8.0, -8.0),
    5: (-1.0, 2.0, 2.0),
}


def _class_mean(
    cls: int,
    t: float,
    x1: int,
    x2: int,
    x3: float,
    b0: float,
    shift: float,
    trajectory_mode: str = "crossing",
) -> float:
    if trajectory_mode == "separated":
        # Ordered intercepts keep all K classes distinct over the full time range.
        return 48.0 + 12.0 * (cls - 1) + b0 + (2.0 + 0.8 * cls) * t - 1.5 * t * t
    if cls == 1:
        return 72.0 + b0 + 3.5 * t - 2.0 * t * t + 0.8 * x1 - 0.4 * x2 + 0.3 * x3
    if cls == 2:
        return 72.0 + b0 + shift * (14.0 - 15.5 * t + 7.5 * t * t) - 0.5 * x1 + 0.7 * x2 - 0.2 * x3
    intercept, linear, quadratic = EXTRA_CLASS_COEFFICIENTS[cls]
    return (
        72.0 + b0 + shift * (intercept + linear * t + quadratic * t * t)
        + 0.3 * x1 - 0.2 * x2 + 0.15 * x3
    )


def _shuffled_classes(subjects: int, n_classes: int, rng: np.random.Generator) -> np.ndarray:
    proportions = np.asarray(CLASS_PROPORTIONS[n_classes], dtype=float)
    counts = np.floor(proportions * subjects).astype(int)
    counts[-1] = subjects - int(counts[:-1].sum())
    classes = np.concatenate([
        np.full(count, class_id, dtype=int)
        for class_id, count in enumerate(counts, start=1)
    ])
    rng.shuffle(classes)
    return classes


def generate_single_marker(subjects: int, timepoints: int, missing_rate: float, seed: int, difficulty: str, classes: int = 2) -> pd.DataFrame:
    spec = DIFFICULTY[difficulty]
    rng = np.random.default_rng(seed)
    rows = []
    grid = np.linspace(0.0, 1.0, timepoints)
    for sid, cls in enumerate(_shuffled_classes(subjects, classes, rng), start=1):
        x1 = int(rng.binomial(1, 0.5))
        x2 = int(rng.binomial(1, 0.45))
        x3 = float(rng.normal())
        b0_sd = {1: 3.0, 2: 3.8, 3: 3.4, 4: 4.2, 5: 4.6}[int(cls)]
        b0 = float(rng.normal(0.0, b0_sd * spec["random_effect"]))
        ordinal_b0 = float(rng.normal(0.0, 0.6))
        keep = rng.random(timepoints) >= min(0.45, missing_rate * spec["missing_rate_multiplier"])
        if keep.sum() < 4:
            keep[:4] = True
        for t in grid[keep]:
            mu = _class_mean(
                cls,
                float(t),
                x1,
                x2,
                x3,
                b0,
                spec["class2_shift"],
                spec.get("trajectory_mode", "crossing"),
            )
            sigma = (5.0 if cls == 1 else 6.0) * spec["noise"]
            if spec.get("trajectory_mode") == "separated":
                oi, ol, oq = ORDINAL_CLASS_COEFFICIENTS[int(cls)]
                ordinal_latent = oi + ol * t + oq * t * t + ordinal_b0 + rng.normal(0.0, 1.0)
                y_ord = int(np.digitize(ordinal_latent, [-2.0, -1.0, 0.0, 1.0, 2.0])) + 1
            else:
                ordinal_latent = (mu - 72.0) / 6.0 + rng.normal(0.0, 0.35 * spec["noise"])
                y_ord = int(np.digitize(ordinal_latent, [-2.5, -1.25, 0.0, 1.25, 2.5])) + 1
            rows.append({"ID": sid, "Time": round(float(t), 8), "Y": round(float(rng.normal(mu, sigma)), 6), "Y_ord": y_ord, "X1": x1, "X2": x2, "X3": round(x3, 6), "generated_class": cls})
    return pd.DataFrame(rows)


def generate_multi_marker(subjects: int, timepoints: int, missing_rate: float, seed: int, difficulty: str, classes: int = 2) -> pd.DataFrame:
    spec = DIFFICULTY[difficulty]
    rng = np.random.default_rng(seed)
    rows = []
    grid = np.linspace(0.0, 1.0, timepoints)
    for sid, cls in enumerate(_shuffled_classes(subjects, classes, rng), start=1):
        x1 = int(rng.binomial(1, 0.5))
        x2 = int(rng.binomial(1, 0.45))
        x3 = float(rng.normal())
        b0 = float(rng.normal(0.0, 1.0 * spec["random_effect"]))
        ordinal_b0 = float(rng.normal(0.0, 0.6))
        keep = rng.random(timepoints) >= min(0.45, missing_rate * spec["missing_rate_multiplier"])
        if keep.sum() < 4:
            keep[:4] = True
        for t in grid[keep]:
            latent = _class_mean(
                cls,
                float(t),
                x1,
                x2,
                x3,
                b0,
                spec["class2_shift"],
                spec.get("trajectory_mode", "crossing"),
            )
            ordinal_shared_eta = None
            if spec.get("trajectory_mode") == "separated":
                oi, ol, oq = ORDINAL_CLASS_COEFFICIENTS[int(cls)]
                ordinal_shared_eta = oi + ol * t + oq * t * t + ordinal_b0
                cont1 = rng.normal(72.0 + 6.0 * ordinal_shared_eta, 3.0)
            else:
                cont1 = rng.normal(latent, 4.5 * spec["noise"])
            cont2_mu = 35.0 + 0.42 * latent + spec["class2_shift"] * MULTI_CLASS_OFFSET[cls] + spec["class2_shift"] * MULTI_CLASS_SLOPE[cls] * t + 1.8 * x1
            cont2 = rng.normal(cont2_mu, 3.8 * spec["noise"])
            beta_eta = -1.1 + 0.028 * (latent - 75.0) + spec["class2_shift"] * BETA_CLASS_OFFSET[cls] + spec["class2_shift"] * BETA_CLASS_SLOPE[cls] * t
            beta_mean = 1.0 / (1.0 + np.exp(-beta_eta))
            beta_precision = 18.0
            beta_marker = rng.beta(max(beta_mean * beta_precision, 0.2), max((1.0 - beta_mean) * beta_precision, 0.2))
            spline_marker = rng.normal(48.0 + 0.55 * latent + 7.0 * np.sin(np.pi * t) - 4.5 * t * t, 4.2 * spec["noise"])
            if spec.get("trajectory_mode") == "separated":
                ordinal_score = ordinal_shared_eta + rng.normal(0.0, 1.0)
                y_ord = int(np.digitize(ordinal_score, [-2.0, -1.0, 0.0, 1.0, 2.0]))
            else:
                ordinal_score = latent + rng.normal(0.0, 5.5 * spec["noise"])
                y_ord = int(np.digitize(ordinal_score, [70.0, 78.0, 86.0]))
            rows.append({"ID": sid, "Time": round(float(t), 8), "Y_cont1": round(float(cont1), 6), "Y_cont2": round(float(cont2), 6), "Y_beta": round(float(np.clip(beta_marker, 0.001, 0.999)), 6), "Y_spline": round(float(spline_marker), 6), "Y_ord": y_ord, "X1": x1, "X2": x2, "X3": round(x3, 6), "generated_class": cls})
    return pd.DataFrame(rows)


def _write_dataset(path: Path, df: pd.DataFrame, metadata: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    path.with_name(path.stem + "_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate fast_lcmm benchmark datasets")
    parser.add_argument("--subjects", type=int, default=500)
    parser.add_argument("--timepoints", type=int, default=24)
    parser.add_argument("--missing-rate", type=float, default=0.02)
    parser.add_argument("--difficulty", choices=sorted(DIFFICULTY), default="moderate")
    parser.add_argument("--classes", type=int, choices=sorted(CLASS_PROPORTIONS), default=2)
    parser.add_argument("--seed", type=int, default=20260613)
    parser.add_argument("--out-root", default=str(ROOT / "validation" / "data" / "generated"))
    args = parser.parse_args()

    out_root = Path(args.out_root)
    single = generate_single_marker(args.subjects, args.timepoints, args.missing_rate, args.seed, args.difficulty, args.classes)
    multi = generate_multi_marker(args.subjects, args.timepoints, args.missing_rate, args.seed + 97, args.difficulty, args.classes)
    suffix = "" if args.difficulty == "moderate" else f"_{args.difficulty}"
    if args.classes != 2:
        suffix += f"_k{args.classes}"
    single_path = out_root / "single_marker" / f"single_marker_n{args.subjects}_t{args.timepoints}{suffix}.csv"
    multi_path = out_root / "multi_marker" / f"multi_marker_n{args.subjects}_t{args.timepoints}{suffix}.csv"
    common = {"subjects": args.subjects, "planned_timepoints": args.timepoints, "missing_rate": args.missing_rate, "difficulty": args.difficulty, "difficulty_parameters": DIFFICULTY[args.difficulty], "classes": args.classes, "class_proportions": CLASS_PROPORTIONS[args.classes], "note": "generated_class is simulation metadata and must be dropped before fitting"}
    _write_dataset(single_path, single, {**common, "name": single_path.stem, "seed": args.seed, "rows": int(len(single)), "columns": list(single.columns)})
    _write_dataset(multi_path, multi, {**common, "name": multi_path.stem, "seed": args.seed + 97, "rows": int(len(multi)), "columns": list(multi.columns)})
    manifest = {"single_marker": {"input": str(single_path), "metadata": str(single_path.with_name(single_path.stem + "_metadata.json")), "rows": int(len(single)), "subjects": int(single["ID"].nunique())}, "multi_marker": {"input": str(multi_path), "metadata": str(multi_path.with_name(multi_path.stem + "_metadata.json")), "rows": int(len(multi)), "subjects": int(multi["ID"].nunique())}}
    (out_root / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"wrote {single_path} rows={len(single)} subjects={single['ID'].nunique()}")
    print(f"wrote {multi_path} rows={len(multi)} subjects={multi['ID'].nunique()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
