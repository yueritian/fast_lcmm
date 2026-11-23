"""Compare FastLCMM and R lcmm reference subset outputs."""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def comb2(n: int) -> float:
    return n * (n - 1) / 2.0


def adjusted_rand_index(a: list[int], b: list[int]) -> float:
    df = pd.DataFrame({"a": a, "b": b})
    tab = pd.crosstab(df["a"], df["b"])
    sum_comb = sum(comb2(int(x)) for x in tab.to_numpy().ravel())
    row_comb = sum(comb2(int(x)) for x in tab.sum(axis=1).to_numpy())
    col_comb = sum(comb2(int(x)) for x in tab.sum(axis=0).to_numpy())
    n = len(df)
    total = comb2(n)
    expected = row_comb * col_comb / total if total else 0.0
    max_index = 0.5 * (row_comb + col_comb)
    denom = max_index - expected
    return float((sum_comb - expected) / denom) if denom else 0.0


def aligned_agreement(fast: list[int], r: list[int], k: int) -> float:
    labels = list(range(1, k + 1))
    best = 0
    for perm in itertools.permutations(labels):
        mapping = dict(zip(labels, perm))
        score = sum(1 for f, rr in zip(fast, r) if mapping.get(f) == rr)
        best = max(best, score)
    return best / len(fast) if fast else 0.0


def read_fast_summary(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def class_counts_text(values: list[int]) -> str:
    counts = pd.Series(values).value_counts().sort_index()
    return ";".join(f"{int(k)}:{int(v)}" for k, v in counts.items())


def add_fast_vs_r_metrics(row: dict, output_root: Path, k: int, role: str, label: str,
                          r_cls: pd.DataFrame, r_time_sec: float) -> None:
    prefix = "fast" if not label else f"fast_{label}"
    model_dir = output_root / f"K{k}"
    fast_summary = read_fast_summary(model_dir / f"{prefix}_summary.json")
    fast_cls = pd.read_csv(model_dir / f"{prefix}_classes.csv")
    merged = fast_cls.merge(r_cls, on="ID", how="inner")
    fast_values = merged["fast_class"].astype(int).tolist()
    r_values = merged["r_class"].astype(int).tolist()

    row[f"{role}_label"] = label or "default"
    row[f"{role}_subjects_compared"] = int(len(merged))
    row[f"{role}_time_sec"] = float(fast_summary["elapsed_sec"])
    row[f"{role}_speedup_r_over_fast"] = (
        r_time_sec / float(fast_summary["elapsed_sec"])
        if float(fast_summary["elapsed_sec"]) else None
    )
    row[f"{role}_loglik"] = float(fast_summary["loglik"])
    row[f"{role}_AIC"] = float(fast_summary["AIC"])
    row[f"{role}_BIC"] = float(fast_summary["BIC"])
    row[f"{role}_delta_BIC_vs_r"] = float(fast_summary["BIC"]) - float(row["r_BIC"])
    row[f"{role}_conv"] = int(fast_summary["conv"])
    row[f"{role}_niter"] = int(fast_summary["niter"])
    row[f"{role}_dtype"] = fast_summary.get("dtype", "")
    row[f"{role}_device"] = fast_summary.get("device", "")
    row[f"{role}_seed"] = fast_summary.get("seed", "")
    row[f"{role}_class_counts"] = class_counts_text(
        fast_cls["fast_class"].astype(int).tolist())
    row[f"{role}_ARI_vs_r"] = adjusted_rand_index(fast_values, r_values)
    row[f"{role}_aligned_agreement_vs_r"] = aligned_agreement(fast_values, r_values, k)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--subset", choices=["50", "100", "300"], required=True)
    parser.add_argument("--k-values", default="2")
    parser.add_argument("--outcome-set", default="core4")
    parser.add_argument("--time-spec", default="quadratic")
    parser.add_argument("--fast-label", default="")
    parser.add_argument("--fast-r-like-label", default="")
    parser.add_argument("--fast-free-label", default="")
    parser.add_argument("--r-label", default="")
    parser.add_argument("--output-name", default="")
    args = parser.parse_args()
    fast_prefix = "fast" if not args.fast_label else f"fast_{args.fast_label}"
    r_prefix = "r" if not args.r_label else f"r_{args.r_label}"
    output_suffix = (
        f"reference_n{args.subset}"
        if args.outcome_set == "core4" and args.time_spec == "quadratic"
        else f"reference_n{args.subset}_{args.outcome_set}_{args.time_spec}"
    )
    output_root = ROOT / "outputs" / output_suffix

    if args.fast_r_like_label or args.fast_free_label:
        if not args.fast_r_like_label or not args.fast_free_label:
            raise ValueError("--fast-r-like-label and --fast-free-label must be provided together")
        rows = []
        for k in [int(x.strip()) for x in args.k_values.split(",") if x.strip()]:
            model_dir = output_root / f"K{k}"
            r_summary = pd.read_csv(model_dir / f"{r_prefix}_summary.csv").iloc[0].to_dict()
            r_cls = pd.read_csv(model_dir / f"{r_prefix}_classes.csv")
            row = {
                "subset": int(args.subset),
                "outcome_set": args.outcome_set,
                "time_spec": args.time_spec,
                "K": k,
                "r_label": args.r_label or "default",
                "r_seed": r_summary.get("seed", ""),
                "r_time_sec": float(r_summary["elapsed_sec"]),
                "r_loglik": float(r_summary["loglik"]),
                "r_AIC": float(r_summary["AIC"]),
                "r_BIC": float(r_summary["BIC"]),
                "r_conv": int(r_summary["conv"]),
                "r_niter": int(r_summary["niter"]),
                "r_class_counts": class_counts_text(
                    r_cls["r_class"].astype(int).tolist()),
            }
            add_fast_vs_r_metrics(
                row, output_root, k, "fast_r_like", args.fast_r_like_label,
                r_cls, float(r_summary["elapsed_sec"]))
            add_fast_vs_r_metrics(
                row, output_root, k, "fast_free", args.fast_free_label,
                r_cls, float(r_summary["elapsed_sec"]))
            row["fast_free_delta_BIC_vs_r_like"] = (
                row["fast_free_BIC"] - row["fast_r_like_BIC"])
            rows.append(row)
        out_name = args.output_name or "r_fast_r_like_fast_free_comparison.csv"
        out = output_root / out_name
        pd.DataFrame(rows).to_csv(out, index=False)
        print(out)
        return

    rows = []
    for k in [int(x.strip()) for x in args.k_values.split(",") if x.strip()]:
        model_dir = output_root / f"K{k}"
        fast_model_dir = model_dir
        r_model_dir = model_dir
        fast_summary = read_fast_summary(fast_model_dir / f"{fast_prefix}_summary.json")
        r_summary = pd.read_csv(r_model_dir / f"{r_prefix}_summary.csv").iloc[0].to_dict()
        fast_cls = pd.read_csv(fast_model_dir / f"{fast_prefix}_classes.csv")
        r_cls = pd.read_csv(r_model_dir / f"{r_prefix}_classes.csv")
        merged = fast_cls.merge(r_cls, on="ID", how="inner")
        ari = adjusted_rand_index(merged["fast_class"].astype(int).tolist(), merged["r_class"].astype(int).tolist())
        agreement = aligned_agreement(merged["fast_class"].astype(int).tolist(), merged["r_class"].astype(int).tolist(), k)
        rows.append({
            "subset": int(args.subset),
            "outcome_set": args.outcome_set,
            "time_spec": args.time_spec,
            "fast_label": args.fast_label or "default",
            "r_label": args.r_label or "default",
            "K": k,
            "subjects_compared": int(len(merged)),
            "fast_time_sec": fast_summary["elapsed_sec"],
            "r_time_sec": r_summary["elapsed_sec"],
            "speedup_r_over_fast": r_summary["elapsed_sec"] / fast_summary["elapsed_sec"] if fast_summary["elapsed_sec"] else None,
            "fast_BIC": fast_summary["BIC"],
            "r_BIC": r_summary["BIC"],
            "fast_conv": fast_summary["conv"],
            "r_conv": r_summary["conv"],
            "ARI": ari,
            "aligned_agreement": agreement,
        })
    if args.fast_label or args.r_label:
        fast_part = args.fast_label or "default"
        r_part = args.r_label or "default"
        out_name = f"fast_{fast_part}_vs_r_{r_part}_comparison.csv"
    else:
        out_name = "fast_vs_r_comparison.csv"
    out = output_root / out_name
    pd.DataFrame(rows).to_csv(out, index=False)
    print(out)


if __name__ == "__main__":
    main()
