from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))

from fast_lcmm._multlcmm import (
    multlcmm_likelihood_diagnostic,
    multlcmm_result_from_r_parameters,
)


CASES = {
    "mult_linear_beta": {
        "fixed": "Y_cont1 + Y_beta ~ Time + I(Time^2)",
        "link": ["linear", "beta"],
    },
}


def strip_simulation_metadata(df: pd.DataFrame) -> pd.DataFrame:
    return df.drop(columns=[c for c in ["generated_class", "true_class"] if c in df.columns])


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate R multlcmm parameters under the FastLCMM likelihood")
    parser.add_argument("--input", required=True)
    parser.add_argument("--r-parameters", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--method", default="mult_linear_beta")
    parser.add_argument("--r-summary")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--gh-nodes", type=int, default=10)
    args = parser.parse_args()

    if args.method not in CASES:
        raise ValueError(f"unsupported method: {args.method}")
    spec = CASES[args.method]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    df = strip_simulation_metadata(pd.read_csv(args.input))

    r_loglik = float("nan")
    r_BIC = float("nan")
    r_AIC = float("nan")
    r_npm = 0
    if args.r_summary:
        rsum = pd.read_csv(args.r_summary)
        match = rsum.loc[rsum["method"] == args.method]
        if not match.empty:
            row = match.iloc[0]
            r_loglik = float(row.get("loglik", r_loglik))
            r_BIC = float(row.get("BIC", r_BIC))
            r_AIC = float(row.get("AIC", r_AIC))
            r_npm = int(row.get("npm", 0))

    result = multlcmm_result_from_r_parameters(
        args.r_parameters,
        method=args.method,
        ng=2,
        loglik=r_loglik,
        BIC=r_BIC,
        AIC=r_AIC,
        npm=r_npm,
        fixed_formula=spec["fixed"],
    )
    diag = multlcmm_likelihood_diagnostic(
        df,
        B=result,
        fixed=spec["fixed"],
        subject="ID",
        random="~ 1",
        link=spec["link"],
        gh_nodes=args.gh_nodes,
        device=args.device,
    )
    row = {
        "method": args.method,
        "r_loglik": r_loglik,
        "r_BIC": r_BIC,
        "fast_loglik_under_r_params": diag["loglik"],
        "fast_BIC_under_r_params": diag["BIC"],
        "BIC_diff_fast_minus_R": diag["BIC"] - r_BIC if pd.notna(r_BIC) else float("nan"),
        "avg_postprob": diag["avg_postprob"],
        "min_class_prop": diag["min_class_prop"],
        "max_class_prop": diag["max_class_prop"],
        "diagnostic": diag["diagnostic"],
    }
    pd.DataFrame([row]).to_csv(out / "r_params_fast_likelihood_summary.csv", index=False)
    print(pd.DataFrame([row]).to_string(index=False))


if __name__ == "__main__":
    main()
