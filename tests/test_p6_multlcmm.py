def test_multlcmm_common_latent_process_smoke():
    import numpy as np

    from fast_lcmm import FastMultLCMMResult, multlcmm, simulate_lcmm

    df = simulate_lcmm(n_subjects=40, n_timepoints=4, n_classes=2, seed=20260613)
    rng = np.random.default_rng(20260612)
    df["Y2"] = 8.0 + 0.6 * df["Y"] + 0.15 * df["Time"] + rng.normal(0, 1.0, len(df))

    model = multlcmm(
        df,
        "Y + Y2 ~ Time",
        subject="ID",
        ng=2,
        random="~ 1",
        rep=1,
        maxiter=4,
        device="cpu",
        verbose=False,
    )

    assert isinstance(model, FastMultLCMMResult)
    assert model.outcomes == ["Y", "Y2"]
    assert model.pprob.shape[0] == model.n_subjects
    assert model.pprob.filter(like="prob_class").shape[1] == 2
    assert np.isfinite(model.BIC)
    assert np.isfinite(model.outcome_loadings).all()
    assert model.outcome_loadings[0] == 1.0
    assert model.outcome_loadings[1] > 0.0


def test_multlcmm_outcome_specific_links_smoke():
    import numpy as np
    import pandas as pd

    from fast_lcmm import FastMultLCMMResult, multlcmm, simulate_lcmm

    df = simulate_lcmm(n_subjects=24, n_timepoints=4, n_classes=2, seed=20260614)
    rng = np.random.default_rng(20260614)
    y_scaled = (df["Y"] - df["Y"].min()) / (df["Y"].max() - df["Y"].min())
    df["Y_beta"] = np.clip(y_scaled + rng.normal(0, 0.03, len(df)), 0.001, 0.999)
    df["Y_spline"] = 20.0 + 0.5 * df["Y"] + 2.0 * np.sin(df["Time"]) + rng.normal(0, 0.5, len(df))
    df["Y_ord"] = pd.qcut(df["Y"], q=4, labels=False, duplicates="drop").astype(int)

    cases = [
        ("Y + Y_beta ~ Time", ["linear", "beta"], None),
        ("Y + Y_spline ~ Time", ["linear", "splines"], None),
        ("Y + Y_ord ~ Time", ["linear", "thresholds"], {"Y_ord": 4}),
    ]
    for fixed, link, n_categories in cases:
        model = multlcmm(
            df,
            fixed,
            subject="ID",
            ng=2,
            random="~ 1",
            link=link,
            n_categories=n_categories,
            rep=1,
            maxiter=2,
            gh_nodes=5,
            device="cpu",
            verbose=False,
        )

        assert isinstance(model, FastMultLCMMResult)
        assert model.pprob.shape[0] == model.n_subjects
        assert np.isfinite(model.BIC)
