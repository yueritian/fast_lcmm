from __future__ import annotations

import os
from itertools import permutations
from pathlib import Path

import numpy as np
import pandas as pd


def save_classification_comparison(version: str, model, r_pp: pd.DataFrame, out_dir: str) -> dict:
    """Save subject-level R-vs-fastlcmm class assignments and confusion table."""
    r_class = r_pp["class"].astype(int).to_numpy()
    fast_class = np.asarray(model.assigned_class, dtype=int) + 1
    if len(r_class) != len(fast_class):
        raise ValueError(
            f"class length mismatch: R={len(r_class)} fastlcmm={len(fast_class)}"
        )

    subject_col = next((col for col in ("ID", "stay_id", "subject_id") if col in r_pp.columns), None)
    if subject_col is not None:
        subject_id = r_pp[subject_col].to_numpy()
    else:
        subject_id = np.asarray(getattr(model, "subject_ids", np.arange(len(r_class))))

    r_labels = sorted(np.unique(r_class).tolist())
    fast_labels = sorted(np.unique(fast_class).tolist())
    best_map = {label: label for label in fast_labels}
    best_matches = -1
    if len(r_labels) == len(fast_labels) and len(fast_labels) <= 8:
        for perm in permutations(r_labels):
            candidate = dict(zip(fast_labels, perm))
            mapped = np.asarray([candidate[x] for x in fast_class], dtype=int)
            matches = int((mapped == r_class).sum())
            if matches > best_matches:
                best_matches = matches
                best_map = candidate

    aligned_fast_class = np.asarray([best_map.get(x, x) for x in fast_class], dtype=int)

    df = pd.DataFrame({
        "subject_id": subject_id,
        "r_class": r_class,
        "fastlcmm_class": fast_class,
        "aligned_fastlcmm_class": aligned_fast_class,
        "same_class_label": r_class == fast_class,
        "same_aligned_class": r_class == aligned_fast_class,
    })
    confusion = pd.crosstab(
        df["r_class"],
        df["fastlcmm_class"],
        rownames=["r_class"],
        colnames=["fastlcmm_class"],
        dropna=False,
    )
    out = Path(out_dir)
    df.to_csv(out / f"{version}_classification_compare.csv", index=False)
    confusion.to_csv(out / f"{version}_classification_confusion.csv")
    aligned_confusion = pd.crosstab(
        df["r_class"],
        df["aligned_fastlcmm_class"],
        rownames=["r_class"],
        colnames=["aligned_fastlcmm_class"],
        dropna=False,
    )
    aligned_confusion.to_csv(out / f"{version}_classification_confusion_aligned.csv")
    return {
        "n_subjects": int(len(df)),
        "same_label_rate": float(df["same_class_label"].mean()),
        "aligned_label_rate": float(df["same_aligned_class"].mean()),
    }
