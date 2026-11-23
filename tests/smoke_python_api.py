"""Direct Python smoke check for FastLCMM public API.

Run from the repository root after installation or from a source checkout:

    python tests/smoke_python_api.py

This is intentionally smaller than the R-vs-FastLCMM validation suite. It only
checks that the Python package can be imported, generated data can be created,
a tiny CPU hlme fit can run, and posterior probabilities can be returned.
"""

from __future__ import annotations

import sys
from pathlib import Path


def _ensure_source_checkout_importable() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    src = repo_root / "src"
    if src.exists():
        sys.path.insert(0, str(src))


def main() -> int:
    _ensure_source_checkout_importable()

    from fast_lcmm import __version__, hlme, postprob, simulate_lcmm

    print(f"[fastlcmm-python-smoke] version: {__version__}")
    data = simulate_lcmm(n_subjects=30, n_timepoints=8, n_classes=2, seed=20260613)
    fit = hlme(
        data,
        fixed="Y ~ Time + I(Time^2)",
        subject="ID",
        ng=2,
        random="~ 1",
        mixture="~ Time + I(Time^2)",
        rep=2,
        maxiter=3,
        device="cpu",
        verbose=False,
    )
    pp = postprob(fit)
    print(f"[fastlcmm-python-smoke] BIC: {fit.BIC:.4f}")
    print(f"[fastlcmm-python-smoke] posterior rows: {len(pp)}")
    print("[fastlcmm-python-smoke] check: ok")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
