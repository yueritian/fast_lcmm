from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[3]

DIFFICULTY = {
    "easy": {"class2_shift": 1.25, "noise": 0.85, "random_effect": 0.80, "missing_rate_multiplier": 0.75},
    "moderate": {"class2_shift": 1.00, "noise": 1.00, "random_effect": 1.00, "missing_rate_multiplier": 1.00},
    "hard": {"class2_shift": 0.62, "noise": 1.35, "random_effect": 1.25, "missing_rate_multiplier": 1.25},
}


def _class_mean(cls: int, t: float, x1: int, x2: int, x3: float, b0: float, shift: float) -> float:
    if cls == 1:
        return 72.0 + b0 + 3.5 * t - 2.0 * t * t + 0.8 * x1 - 0.4 * x2 + 0.3 * x3
    return 72.0 + b0 + shift * (14.0 - 15.5 * t + 7.5 * t * t) - 0.5 * x1 + 0.7 * x2 - 0.2 * x3


def _shuffled_classes(subjects: int, rng: np.random.Generator) -> np.ndarray:
    n1 = int(round(subjects * 0.54))
    classes = np.array([1] * n1 + [2] * (subjects - n1), dtype=int)
    rng.shuffle(classes)
    return classes


def generate_single_marker(subjects: int, timepoints: int, missing_rate: float, seed: int, difficulty: str) -> pd.DataFrame:
    spec = DIFFICULTY[difficulty]
    rng = np.random.default_rng(seed)
    rows = []
    grid = np.linspace(0.0, 1.0, timepoints)
    for sid, cls in enumerate(_shuffled_classes(subjects, rng), start=1):
        x1 = int(rng.binomial(1, 0.5))
        x2 = int(rng.binomial(1, 0.45))
        x3 = float(rng.normal())
        b0 = float(rng.normal(0.0, (3.0 if cls == 1 else 3.8) * spec["random_effect"]))
        keep = rng.random(timepoints) >= min(0.45, missing_rate * spec["missing_rate_multiplier"])
        if keep.sum() < 4:
            keep[:4] = True
        for t in grid[keep]:
            mu = _class_mean(cls, float(t), x1, x2, x3, b0, spec["class2_shift"])
            sigma = (5.0 if cls == 1 else 6.0) * spec["noise"]
            rows.append({"ID": sid, "Time": round(float(t), 8), "Y": round(float(rng.normal(mu, sigma)), 6), "X1": x1, "X2": x2, "X3": round(x3, 6), "generated_class": cls})
    return pd.DataFrame(rows)


def generate_multi_marker(subjects: int, timepoints: int, missing_rate: float, seed: int, difficulty: str) -> pd.DataFrame:
    spec = DIFFICULTY[difficulty]
    rng = np.random.default_rng(seed)
    rows = []
    grid = np.linspace(0.0, 1.0, timepoints)
    for sid, cls in enumerate(_shuffled_classes(subjects, rng), start=1):
        x1 = int(rng.binomial(1, 0.5))
        x2 = int(rng.binomial(1, 0.45))
        x3 = float(rng.normal())
        b0 = float(rng.normal(0.0, 1.0 * spec["random_effect"]))
        keep = rng.random(timepoints) >= min(0.45, missing_rate * spec["missing_rate_multiplier"])
        if keep.sum() < 4:
            keep[:4] = True
        for t in grid[keep]:
            latent = _class_mean(cls, float(t), x1, x2, x3, b0, spec["class2_shift"])
            cont1 = rng.normal(latent, 4.5 * spec["noise"])
            cont2_mu = 35.0 + 0.42 * latent + spec["class2_shift"] * (-4.5 if cls == 1 else 5.5) + spec["class2_shift"] * (4.0 if cls == 1 else -3.0) * t + 1.8 * x1
            cont2 = rng.normal(cont2_mu, 3.8 * spec["noise"])
            beta_eta = -1.1 + 0.028 * (latent - 75.0) + spec["class2_shift"] * (-0.35 if cls == 1 else 0.55) + spec["class2_shift"] * (0.45 if cls == 1 else -0.25) * t
            beta_mean = 1.0 / (1.0 + np.exp(-beta_eta))
            beta_precision = 18.0
            beta_marker = rng.beta(max(beta_mean * beta_precision, 0.2), max((1.0 - beta_mean) * beta_precision, 0.2))
            spline_marker = rng.normal(48.0 + 0.55 * latent + 7.0 * np.sin(np.pi * t) - 4.5 * t * t, 4.2 * spec["noise"])
            ordinal_score = latent + rng.normal(0.0, 5.5 * spec["noise"])
            rows.append({"ID": sid, "Time": round(float(t), 8), "Y_cont1": round(float(cont1), 6), "Y_cont2": round(float(cont2), 6), "Y_beta": round(float(np.clip(beta_marker, 0.001, 0.999)), 6), "Y_spline": round(float(spline_marker), 6), "Y_ord": int(np.digitize(ordinal_score, [70.0, 78.0, 86.0])), "X1": x1, "X2": x2, "X3": round(x3, 6), "generated_class": cls})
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
    parser.add_argument("--seed", type=int, default=20260613)
    parser.add_argument("--out-root", default=str(ROOT / "validation" / "data" / "generated"))
    args = parser.parse_args()

    out_root = Path(args.out_root)
    single = generate_single_marker(args.subjects, args.timepoints, args.missing_rate, args.seed, args.difficulty)
    multi = generate_multi_marker(args.subjects, args.timepoints, args.missing_rate, args.seed + 97, args.difficulty)
    suffix = "" if args.difficulty == "moderate" else f"_{args.difficulty}"
    single_path = out_root / "single_marker" / f"single_marker_n{args.subjects}_t{args.timepoints}{suffix}.csv"
    multi_path = out_root / "multi_marker" / f"multi_marker_n{args.subjects}_t{args.timepoints}{suffix}.csv"
    common = {"subjects": args.subjects, "planned_timepoints": args.timepoints, "missing_rate": args.missing_rate, "difficulty": args.difficulty, "difficulty_parameters": DIFFICULTY[args.difficulty], "classes": 2, "class_proportions": [0.54, 0.46], "note": "generated_class is simulation metadata"}
    _write_dataset(single_path, single, {**common, "name": single_path.stem, "seed": args.seed, "rows": int(len(single)), "columns": list(single.columns)})
    _write_dataset(multi_path, multi, {**common, "name": multi_path.stem, "seed": args.seed + 97, "rows": int(len(multi)), "columns": list(multi.columns)})
    manifest = {"single_marker": {"input": str(single_path), "metadata": str(single_path.with_name(single_path.stem + "_metadata.json")), "rows": int(len(single)), "subjects": int(single["ID"].nunique())}, "multi_marker": {"input": str(multi_path), "metadata": str(multi_path.with_name(multi_path.stem + "_metadata.json")), "rows": int(len(multi)), "subjects": int(multi["ID"].nunique())}}
    (out_root / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"wrote {single_path} rows={len(single)} subjects={single['ID'].nunique()}")
    print(f"wrote {multi_path} rows={len(multi)} subjects={multi['ID'].nunique()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
