from __future__ import annotations

import argparse
import json
import sys
import time
from itertools import permutations
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "validation"))

from fast_lcmm import (
    adjusted_rand_index,
    multlcmm,
)
from fast_lcmm._multlcmm import (
    multlcmm_likelihood_diagnostic,
    multlcmm_result_from_r_parameters,
)
from _classification import save_classification_comparison
from _summary_schema import write_validation_tables


CASES = {
    "mult_linear_linear": {
        "fixed": "Y_cont1 + Y_cont2 ~ Time + I(Time^2)",
        "link": ["linear", "linear"],
        "note": "continuous Gaussian common latent process",
    },
    "mult_linear_beta": {
        "fixed": "Y_cont1 + Y_beta ~ Time + I(Time^2)",
        "link": ["linear", "beta"],
        "note": "linear + beta multivariate common latent process",
    },
    "mult_linear_splines": {
        "fixed": "Y_cont1 + Y_spline ~ Time + I(Time^2)",
        "link": ["linear", "splines"],
        "note": "linear + splines multivariate common latent process",
    },
    "mult_linear_thresholds": {
        "fixed": "Y_cont1 + Y_ord ~ Time + I(Time^2)",
        "link": ["linear", "thresholds"],
        "n_categories": {"Y_ord": 4},
        "note": "linear + thresholds multivariate common latent process",
    },
}


def strip_simulation_metadata(df: pd.DataFrame) -> pd.DataFrame:
    """Return fitting data with simulation-only labels removed."""
    return df.drop(columns=[c for c in ["generated_class", "true_class"] if c in df.columns])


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


def truth_for_model(df: pd.DataFrame, model) -> np.ndarray:
    truth_lookup = df.groupby("ID")["generated_class"].first()
    truth = truth_lookup.reindex(np.asarray(model.subject_ids))
    if truth.isna().any():
        raise ValueError("model subject IDs do not align with generated truth labels")
    return truth.to_numpy(dtype=int)


def save_fast_parameters(model, path: Path) -> None:
    """Write multlcmm fast estimates for R-vs-fast audit."""
    rows = []
    latent = np.asarray(getattr(model, "latent_fixef", []), dtype=float)
    if latent.ndim == 2 and latent.size:
        for k in range(latent.shape[0]):
            for j in range(latent.shape[1]):
                label = "intercept" if j == 0 else ("Time" if j == 1 else f"Time^{j}")
                rows.append({"parameter": f"latent_fixef class{k + 1} {label}", "estimate": latent[k, j]})
    for name, arr_name in [
        ("outcome_intercept", "outcome_intercepts"),
        ("outcome_loading", "outcome_loadings"),
        ("stderr", "stderr"),
        ("proportion", "proportions"),
    ]:
        arr = np.asarray(getattr(model, arr_name, []), dtype=float)
        for idx, value in enumerate(arr.reshape(-1)):
            rows.append({"parameter": f"{name} {idx + 1}", "estimate": value})
    for m, params in enumerate(getattr(model, "link_params", []) or []):
        for key, value in params.items():
            if key == "link":
                continue
            rows.append({"parameter": f"link {m + 1} {params.get('link', '')} {key}", "estimate": value})
    ranef = np.asarray(getattr(model, "ranef_var", []), dtype=float)
    if ranef.ndim == 2 and ranef.size:
        for a in range(ranef.shape[0]):
            for b in range(ranef.shape[1]):
                rows.append({"parameter": f"ranef_var [{a + 1},{b + 1}]", "estimate": ranef[a, b]})
    pd.DataFrame(rows).to_csv(path, index=False)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--rep", type=int, default=50)
    parser.add_argument("--maxiter", type=int, default=10)
    parser.add_argument("--ng", type=int, default=2)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--methods", default="all")
    parser.add_argument("--gh-nodes", type=int, default=10)
    parser.add_argument("--optimizer-strategy", default="staged")
    parser.add_argument(
        "--start-strategies",
        default=None,
        help="explicit override; with B, the public default None resolves to random_minit",
    )
    parser.add_argument("--dtype", default="auto")
    parser.add_argument("--seed", type=int, default=917)
    args = parser.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(args.input)
    if "Y_ord" in df.columns:
        df["Y_ord"] = df["Y_ord"].astype(float)
    fit_df = strip_simulation_metadata(df)

    selected = list(CASES) if args.methods == "all" else [x.strip() for x in args.methods.split(",") if x.strip()]
    r_summary_path = out / "r_summary.csv"
    r_summary = pd.read_csv(r_summary_path) if r_summary_path.exists() else pd.DataFrame()
    rows = []
    rep_rows = []
    for method in selected:
        spec = CASES[method]
        t0 = time.perf_counter()
        common = dict(
            data=fit_df,
            fixed=spec["fixed"],
            subject="ID",
            random="~ 1",
            link=spec["link"],
            n_categories=spec.get("n_categories"),
            maxiter=args.maxiter,
            gh_nodes=args.gh_nodes,
            optimizer_strategy=args.optimizer_strategy,
            start_strategies=args.start_strategies,
            device=args.device,
            dtype=args.dtype,
            seed=args.seed,
            verbose=False,
        )
        if args.ng <= 1:
            model = multlcmm(ng=args.ng, rep=args.rep, **common)
        else:
            # Match the R reference path: a one-class minit followed by the
            # target K-class fit initialized from that model.
            minit = multlcmm(ng=1, rep=1, **common)
            model = multlcmm(ng=args.ng, rep=args.rep, B=minit, **common)
        elapsed = time.perf_counter() - t0
        model.pprob.to_csv(out / f"{method}_fast_postprob.csv", index=False)
        save_fast_parameters(model, out / f"{method}_fast_parameters.csv")
        row = {
            "method": method,
            "ng": int(args.ng),
            "fast_loglik": float(model.loglik),
            "fast_BIC": float(model.BIC),
            "fast_conv": int(model.conv),
            "fast_time_sec": elapsed,
            "generated_ari": np.nan,
            "generated_aligned": np.nan,
            "r_ari": np.nan,
            "r_aligned": np.nan,
            "BIC_diff_fast_minus_R": np.nan,
            "note": spec["note"],
            "optimizer_strategy": getattr(model, "optimizer_strategy", ""),
            "start_strategy": getattr(model, "start_strategy", ""),
            "optimization_notes": json.dumps(getattr(model, "optimization_notes", {}) or {}, sort_keys=True),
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
            r_time_col = "time_sec" if "time_sec" in rr.index else "runtime_sec"
            row["r_loglik"] = float(rr["loglik"])
            row["r_BIC"] = float(rr["BIC"])
            row["r_conv"] = rr["conv"] if "conv" in rr.index else np.nan
            row["r_time_sec"] = float(rr[r_time_col])
            row["speedup_fast_vs_R"] = float(rr[r_time_col]) / elapsed if elapsed > 0 else np.nan
            row["BIC_diff_fast_minus_R"] = float(model.BIC) - float(rr["BIC"])
            for col in ["minit_loglik", "minit_BIC", "minit_AIC", "minit_npm", "minit_conv"]:
                if col in rr.index:
                    row[f"r_{col}"] = rr[col]
            if method == "mult_linear_thresholds" and "minit_BIC" in rr.index:
                row["thresholds_interpretation"] = (
                    "R ng=1 minit and ng=2 target fit are both reported; "
                    "thresholds loglik/BIC parity should be read under matched integration, initialization, and iteration settings."
                )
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
            r_param_path = out / f"{method}_r_parameters.csv"
            if method == "mult_linear_beta" and r_param_path.exists():
                try:
                    r_param_result = multlcmm_result_from_r_parameters(
                        r_param_path,
                        method=method,
                        ng=int(args.ng),
                        loglik=float(rr["loglik"]),
                        BIC=float(rr["BIC"]),
                        AIC=float(rr["AIC"]) if "AIC" in rr.index else np.nan,
                        npm=int(rr["npm"]) if "npm" in rr.index else 0,
                        fixed_formula=spec["fixed"],
                    )
                    r_diag = multlcmm_likelihood_diagnostic(
                        fit_df,
                        B=r_param_result,
                        fixed=spec["fixed"],
                        subject="ID",
                        random="~ 1",
                        link=spec["link"],
                        gh_nodes=args.gh_nodes,
                        device=args.device,
                        dtype=(getattr(model, "optimization_notes", {}) or {}).get("dtype", "float64"),
                    )
                    row["fast_BIC_under_R_params"] = r_diag["BIC"]
                    row["BIC_diff_fast_under_R_params_minus_R"] = r_diag["BIC"] - float(rr["BIC"])
                    row["fast_loglik_under_R_params"] = r_diag["loglik"]
                    row["R_parameter_diagnostic_dtype"] = r_diag["dtype"]
                    pd.DataFrame([{
                        "method": method,
                        "r_loglik": float(rr["loglik"]),
                        "r_BIC": float(rr["BIC"]),
                        "fast_loglik_under_r_params": r_diag["loglik"],
                        "fast_BIC_under_r_params": r_diag["BIC"],
                        "BIC_diff_fast_minus_R": r_diag["BIC"] - float(rr["BIC"]),
                        "avg_postprob": r_diag["avg_postprob"],
                        "min_class_prop": r_diag["min_class_prop"],
                        "max_class_prop": r_diag["max_class_prop"],
                        "diagnostic": r_diag["diagnostic"],
                    }]).to_csv(out / "r_params_fast_likelihood_summary.csv", index=False)
                except Exception as exc:
                    row["likelihood_diagnostic"] = str(exc)
        rows.append(row)
        pd.DataFrame(rows).to_csv(out / "comparison_summary.csv", index=False)
        write_validation_tables(out, rows, rep_rows)
        print(f"[fast_lcmm] {method}: time={elapsed:.2f}s BIC={model.BIC:.3f}")


if __name__ == "__main__":
    main()
