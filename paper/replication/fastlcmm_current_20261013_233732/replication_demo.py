"""Public CPU tutorial, separate from manuscript benchmark datasets."""
import argparse
from pathlib import Path
from fast_lcmm import hlme, simulate_lcmm, summarytable

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    data = simulate_lcmm(n_subjects=50, n_timepoints=10, n_classes=2, seed=42).drop(columns=["true_class"])
    data.to_csv(out / "public_input.csv", index=False)
    controls = dict(data=data, fixed="Y ~ Time", subject="ID", random="~ 1", device="cpu", dtype="float64", seed=13, verbose=False)
    m1 = hlme(ng=1, rep=1, maxiter=100, **controls)
    m2 = hlme(ng=2, mixture="~ Time", B=m1, rep=5, maxiter=100, **controls)
    summarytable(m1, m2).to_csv(out / "model_comparison.csv", index=False)
    m2.pprob.to_csv(out / "public_posterior.csv", index=False)
    (out / "diagnostics.txt").write_text(repr(m2.rep_diagnostics), encoding="utf-8")

if __name__ == "__main__":
    main()
