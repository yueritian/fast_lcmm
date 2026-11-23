from __future__ import annotations

import argparse
import sys
import time
from itertools import permutations
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "validation"))

from fast_lcmm import adjusted_rand_index, hlme, lcmm, multlcmm
from _classification import save_classification_comparison
from _compare_utils import original_scale_bic, original_scale_loglik
from _summary_schema import write_validation_tables


METHODS = [
    "hlme_random_intercept",
    "hlme_random_slope",
    "hlme_classmb",
    "lcmm_linear",
    "lcmm_beta",
    "lcmm_splines",
    "lcmm_thresholds",
]
OPTIONAL = ["multlcmm_continuous"]


def aligned_rate(reference: np.ndarray, candidate: np.ndarray) -> float:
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


def prepare_data(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    span = float(df["Y"].max() - df["Y"].min())
    df["Y01"] = np.clip((df["Y"] - df["Y"].min()) / span, 1e-4, 1 - 1e-4)
    if "Y_ord" in df.columns:
        df["Yord"] = df["Y_ord"].astype(int)
    else:
        # Backward-compatible fallback for legacy benchmark inputs only.
        df["Yord"] = pd.qcut(df["Y"], q=4, labels=False, duplicates="drop").astype(int) + 1
    df["Y2"] = df["Y"] + 0.25 * np.sin(df["Time"]) + np.random.default_rng(123).normal(0, 0.15, len(df))
    return df


def strip_simulation_metadata(df: pd.DataFrame) -> pd.DataFrame:
    """Return fitting data with simulation-only labels removed.

    `generated_class` is useful for external validation metrics, but it must
    never be present in the data frame passed to fast_lcmm fitting functions.
    Keeping this separation explicit makes leakage audits reproducible.
    """
    return df.drop(columns=[c for c in ["generated_class", "true_class"] if c in df.columns])


def truth_for_model(df: pd.DataFrame, model) -> np.ndarray:
    truth_lookup = df.groupby("ID")["generated_class"].first()
    truth = truth_lookup.reindex(np.asarray(model.subject_ids))
    if truth.isna().any():
        raise ValueError("model subject IDs do not align with generated truth labels")
    return truth.to_numpy(dtype=int)


def save_fast_parameters(model, path: Path) -> None:
    """Write auditable fast_lcmm estimates in a simple long CSV format."""
    rows = []
    fixef = np.asarray(getattr(model, "fixef", []), dtype=float)
    if fixef.ndim == 2 and fixef.size:
        for k in range(fixef.shape[0]):
            for j in range(fixef.shape[1]):
                label = "intercept" if j == 0 else ("Time" if j == 1 else f"Time^{j}")
                rows.append({"parameter": f"fixef class{k + 1} {label}", "estimate": fixef[k, j]})
    proportions = np.asarray(getattr(model, "proportions", []), dtype=float)
    for k, value in enumerate(proportions):
        rows.append({"parameter": f"proportion class{k + 1}", "estimate": value})
    stderr = np.asarray(getattr(model, "stderr", []), dtype=float)
    for k, value in enumerate(stderr):
        rows.append({"parameter": f"stderr class{k + 1}", "estimate": value})
    ranef = np.asarray(getattr(model, "ranef_var", []), dtype=float)
    if ranef.ndim == 3 and ranef.size:
        for k in range(ranef.shape[0]):
            for a in range(ranef.shape[1]):
                for b in range(ranef.shape[2]):
                    rows.append({"parameter": f"ranef_var class{k + 1} [{a + 1},{b + 1}]", "estimate": ranef[k, a, b]})
    pd.DataFrame(rows).to_csv(path, index=False)


def fit_fast(method: str, df: pd.DataFrame, ng: int, rep: int, maxiter: int, device: str, seed: int):
    def fit_model(target_ng: int, B=None):
        kwargs = dict(subject="ID", ng=target_ng, rep=rep, maxiter=maxiter, device=device, seed=seed, verbose=False, B=B)
        if method == "hlme_random_intercept":
            return hlme(df, "Y ~ Time + I(Time^2)", random="~ 1", mixture="~ Time + I(Time^2)", nwg=True, **kwargs)
        if method == "hlme_random_slope":
            return hlme(df, "Y ~ Time + I(Time^2)", random="~ Time", mixture="~ Time + I(Time^2)", idiag=True, nwg=True, **kwargs)
        if method == "hlme_classmb":
            return hlme(df, "Y ~ Time + I(Time^2)", random="~ 1", mixture="~ Time + I(Time^2)", classmb="~ X1 + X2", nwg=True, **kwargs)
        if method == "lcmm_linear":
            return lcmm(df, "Y ~ Time + I(Time^2)", random="~ 1", mixture="~ Time + I(Time^2)", link="linear", **kwargs)
        if method == "lcmm_beta":
            return lcmm(df, "Y01 ~ Time + I(Time^2)", random="~ 1", mixture="~ Time + I(Time^2)", link="beta", **kwargs)
        if method == "lcmm_splines":
            return lcmm(df, "Y ~ Time + I(Time^2)", random="~ 1", mixture="~ Time + I(Time^2)", link="splines", intnodes=5, **kwargs)
        if method == "lcmm_thresholds":
            return lcmm(df, "Yord ~ Time + I(Time^2)", random="~ 1", mixture="~ Time + I(Time^2)", link="thresholds", n_categories=4, **kwargs)
        if method == "multlcmm_continuous":
            return multlcmm(df, "Y + Y2 ~ Time + I(Time^2)", subject="ID", ng=target_ng, random="~ 1", rep=rep, maxiter=maxiter, device=device, verbose=False)
        raise ValueError(f"unknown method: {method}")

    if ng <= 1 or method == "multlcmm_continuous":
        return fit_model(ng)
    # Match the R reference strategy: fit a one-class model first, then use it
    # as the deterministic starting point for the K-class fit.
    m1 = fit_model(1)
    return fit_model(ng, B=m1)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--rep", type=int, default=50)
    parser.add_argument("--maxiter", type=int, default=10)
    parser.add_argument("--ng", type=int, default=2)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--methods", default="all")
    args = parser.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    df = prepare_data(Path(args.input))
    fit_df = strip_simulation_metadata(df)
    selected = METHODS if args.methods == "all" else [x.strip() for x in args.methods.split(",") if x.strip()]
    rows = []
    rep_rows = []
    r_summary_path = out / "r_summary.csv"
    r_summary = pd.read_csv(r_summary_path) if r_summary_path.exists() else pd.DataFrame()

    for method in selected:
        t0 = time.perf_counter()
        model = fit_fast(method, fit_df, args.ng, args.rep, args.maxiter, args.device, args.seed)
        elapsed = time.perf_counter() - t0
        pp = model.pprob.copy()
        pp.to_csv(out / f"{method}_fast_postprob.csv", index=False)
        save_fast_parameters(model, out / f"{method}_fast_parameters.csv")

        fast_loglik = original_scale_loglik(model) if hasattr(model, "_y_std") else float(model.loglik)
        fast_bic = original_scale_bic(model) if hasattr(model, "_y_std") else float(model.BIC)
        row = {
            "method": method,
            "ng": int(args.ng),
            "fast_loglik": fast_loglik,
            "fast_BIC": fast_bic,
            "fast_conv": int(model.conv),
            "fast_time_sec": elapsed,
            "generated_ari": np.nan,
            "generated_aligned": np.nan,
            "r_ari": np.nan,
            "r_aligned": np.nan,
            "BIC_diff_fast_minus_R": np.nan,
        }
        diagnostics = getattr(model, "rep_diagnostics", []) or []
        if diagnostics:
            for item in diagnostics:
                rep_rows.append({"method": method, "ng": int(args.ng), **item})
        else:
            for rep_idx, rep_loglik in enumerate(getattr(model, "rep_logliks", []) or [], start=1):
                rep_rows.append({
                    "method": method,
                    "ng": int(args.ng),
                    "rep": rep_idx,
                    "fast_loglik": rep_loglik,
                })
        if "generated_class" in df.columns:
            gen = truth_for_model(df, model)
            fast_class = np.asarray(model.assigned_class, dtype=int) + 1
            if len(gen) == len(fast_class):
                row["generated_ari"] = adjusted_rand_index(gen, fast_class)
                if int(args.ng) == int(np.unique(gen).size):
                    row["generated_aligned"] = aligned_rate(gen, fast_class)

        if not r_summary.empty and method in set(r_summary["method"]):
            rr = r_summary.loc[r_summary["method"] == method].iloc[0]
            row["r_loglik"] = float(rr["loglik"])
            row["r_BIC"] = float(rr["BIC"])
            row["r_conv"] = rr["conv"] if "conv" in rr.index else np.nan
            row["r_time_sec"] = float(rr["time_sec"])
            row["speedup_fast_vs_R"] = float(rr["time_sec"]) / elapsed if elapsed > 0 else np.nan
            row["BIC_diff_fast_minus_R"] = fast_bic - float(rr["BIC"])
            r_pp_path = out / f"{method}_r_postprob.csv"
            if r_pp_path.exists():
                try:
                    comp = save_classification_comparison(method, model, pd.read_csv(r_pp_path), str(out))
                    r_class = pd.read_csv(r_pp_path)["class"].to_numpy(dtype=int)
                    fast_class = np.asarray(model.assigned_class, dtype=int) + 1
                    if len(r_class) == len(fast_class):
                        row["r_ari"] = adjusted_rand_index(r_class, fast_class)
                        row["r_aligned"] = comp["aligned_label_rate"]
                except Exception as exc:
                    row["classification_note"] = str(exc)
        rows.append(row)
        pd.DataFrame(rows).to_csv(out / "comparison_summary.csv", index=False)
        write_validation_tables(out, rows, rep_rows)
        print(f"[fast_lcmm] {method}: time={elapsed:.2f}s BIC={fast_bic:.3f}")


if __name__ == "__main__":
    main()
