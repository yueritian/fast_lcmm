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


def test_mult_threshold_identical_classes_preserve_mixture_likelihood():
    """Duplicating an identical class must not change the model likelihood."""
    import pandas as pd
    import torch

    from fast_lcmm._multlcmm import CommonLatentProcessLCMM, _prepare_multivariate

    df = pd.DataFrame({
        "ID": [1, 1, 2, 2],
        "Time": [0.0, 1.0, 0.0, 1.0],
        "Y_cont": [0.2, -0.1, 0.5, 0.3],
        "Y_ord": [0.0, 1.0, 2.0, 3.0],
    })
    tensors = _prepare_multivariate(
        df,
        "Y_cont + Y_ord ~ Time",
        "ID",
        "~ 1",
        torch.device("cpu"),
        tensor_dtype=torch.float64,
        standardize_y=False,
    )
    kwargs = dict(
        p=tensors["n_fixed"],
        q=1,
        M=2,
        link_names=["linear", "thresholds"],
        link_kwargs=[{}, {"n_categories": 4}],
        gh_nodes=16,
    )
    one = CommonLatentProcessLCMM(K=1, **kwargs).to(dtype=torch.float64)
    two = CommonLatentProcessLCMM(K=2, **kwargs).to(dtype=torch.float64)
    with torch.no_grad():
        # The first-class latent intercept is fixed to zero for identification.
        one.beta[0].copy_(torch.tensor([0.0, -0.2], dtype=torch.float64))
        one.log_sigma.copy_(torch.tensor([-0.1, 0.2], dtype=torch.float64))
        one.chol_D.copy_(torch.tensor([-0.4], dtype=torch.float64))
        two.beta[0].copy_(one.beta[0])
        two.beta[1].copy_(one.beta[0])
        two.log_sigma.copy_(one.log_sigma)
        two.chol_D.copy_(one.chol_D)
        two.pi_logits.zero_()
        two.link_fns.load_state_dict(one.link_fns.state_dict())

    args = (
        tensors["X"], tensors["Z"], tensors["Y_raw"],
        tensors["subject_idx"], tensors["N"],
    )
    torch.testing.assert_close(one.compute_loglik(*args), two.compute_loglik(*args))


def test_multlcmm_lcmm_gridsearch_like_start_alias():
    import numpy as np

    from fast_lcmm import multlcmm, simulate_lcmm

    df = simulate_lcmm(n_subjects=18, n_timepoints=4, n_classes=2, seed=20260703)
    rng = np.random.default_rng(20260703)
    df["Y2"] = 0.5 * df["Y"] + rng.normal(0, 0.4, len(df))

    minit = multlcmm(
        df,
        "Y + Y2 ~ Time",
        subject="ID",
        ng=1,
        random="~ 1",
        rep=1,
        maxiter=2,
        device="cpu",
        verbose=False,
    )
    model = multlcmm(
        df,
        "Y + Y2 ~ Time",
        subject="ID",
        ng=2,
        random="~ 1",
        rep=2,
        maxiter=2,
        B=minit,
        start_strategies="lcmm_gridsearch_like",
        device="cpu",
        seed=20260703,
        verbose=False,
    )

    assert model.optimization_notes["requested_start_strategies"] == "lcmm_gridsearch_like"
    assert model.optimization_notes["start_strategies"] == "lcmm_gridsearch_like_narrow"
    assert model.optimization_notes["start_sampler"] == "lcmm_gridsearch_like_narrow_full_vector_diagonal_covariance"
    assert model.optimization_notes["start_covariance_source"] == "fast_observed_hessian"
    assert model.optimization_notes["dtype"] == "float64"
    assert model.optimization_notes["seed"] == 20260703
    assert model.optimization_notes["seed_strategy"] == "single_cpu_rng_stream"
    assert {row["start_strategy"] for row in model.rep_diagnostics[:2]} == {
        "lcmm_gridsearch_like_narrow",
    }
    assert {row["start_sampler"] for row in model.rep_diagnostics[:2]} == {
        "lcmm_gridsearch_like_narrow_full_vector_diagonal_covariance",
    }
    assert "chol_D[0]" not in minit.random_start_names
    assert "std.err[0]" in minit.random_start_names
    assert "std.err[1]" in minit.random_start_names
    assert "link_fns.0.scale" in minit.random_start_names
    assert "link_fns.1.scale" in minit.random_start_names
    assert np.isfinite(model.BIC)


def test_multlcmm_diversified_minit_k2_to_k5_smoke():
    import numpy as np

    from fast_lcmm import multlcmm, simulate_lcmm

    df = simulate_lcmm(n_subjects=20, n_timepoints=4, n_classes=3, seed=20260710)
    rng = np.random.default_rng(20260710)
    df["Y2"] = 0.7 * df["Y"] + rng.normal(0, 0.5, len(df))
    minit = multlcmm(
        df,
        "Y + Y2 ~ Time",
        subject="ID",
        ng=1,
        random="~ 1",
        rep=1,
        maxiter=2,
        device="cpu",
        dtype="float64",
        seed=20260710,
        verbose=False,
    )

    for k in range(2, 6):
        model = multlcmm(
            df,
            "Y + Y2 ~ Time",
            subject="ID",
            ng=k,
            random="~ 1",
            rep=2,
            maxiter=2,
            B=minit,
            device="cpu",
            dtype="float64",
            seed=20260710,
            verbose=False,
        )
        assert model.ng == k
        assert model.pprob.shape == (model.n_subjects, k + 2)
        assert len(model.assigned_class) == model.n_subjects
        assert np.isfinite(model.loglik)
        assert np.isfinite(model.BIC)
        assert model.optimization_notes["start_strategies"] == (
            "trajectory_kmeans,residual_quantile,time_slope,link_mean,random_minit"
        )
        assert model.optimization_notes["seed"] == 20260710
        assert [row["start_strategy"] for row in model.rep_diagnostics[:2]] == [
            "trajectory_kmeans",
            "residual_quantile",
        ]
        polish = next(
            row for row in model.rep_diagnostics
            if row["start_strategy"] == "polish_finalist"
        )
        assert 0.0 <= polish["min_class_prop"] <= polish["max_class_prop"] <= 1.0
        assert polish["class_support_satisfied"] == (
            np.isfinite(polish["loglik"]) and polish["min_class_prop"] >= 0.01
        )


def test_multlcmm_start_strategy_requires_minit_when_explicit():
    import numpy as np

    from fast_lcmm import multlcmm, simulate_lcmm

    df = simulate_lcmm(n_subjects=12, n_timepoints=3, n_classes=2, seed=20260711)
    rng = np.random.default_rng(20260711)
    df["Y2"] = 0.6 * df["Y"] + rng.normal(0, 0.4, len(df))

    default_fit = multlcmm(
        df,
        "Y + Y2 ~ Time",
        subject="ID",
        ng=2,
        rep=1,
        maxiter=2,
        device="cpu",
        seed=20260711,
        verbose=False,
    )
    assert default_fit.optimization_notes["requested_start_strategies"] == "default"
    assert default_fit.optimization_notes["start_strategies"] == "random"
    assert {row["start_strategy"] for row in default_fit.rep_diagnostics[:1]} == {"random"}

    try:
        multlcmm(
            df,
            "Y + Y2 ~ Time",
            subject="ID",
            ng=2,
            rep=1,
            maxiter=2,
            start_strategies="lcmm_gridsearch_like",
            device="cpu",
            verbose=False,
        )
    except ValueError as exc:
        assert "require B" in str(exc)
    else:
        raise AssertionError("explicit minit strategy without B should fail")


def test_multlcmm_beta_respects_requested_maxiter_without_special_refinement():
    import numpy as np

    from fast_lcmm import multlcmm, simulate_lcmm

    df = simulate_lcmm(n_subjects=8, n_timepoints=3, n_classes=2, seed=20260712)
    df["Y_beta"] = 1.0 / (1.0 + np.exp(-(df["Y"] - df["Y"].mean()) / df["Y"].std()))

    model = multlcmm(
        df,
        "Y + Y_beta ~ Time",
        subject="ID",
        ng=2,
        random="~ 1",
        link=["linear", "beta"],
        rep=1,
        maxiter=12,
        gh_nodes=3,
        device="cpu",
        dtype="float64",
        seed=20260712,
        verbose=False,
    )

    notes = model.optimization_notes
    assert notes["requested_maxiter"] == 12
    assert notes["effective_start_maxiter"] == 12
    assert "beta_anchor_active" not in notes
    assert "beta_refinement_active" not in notes
    assert all("beta_link_shape_refine" not in row["start_strategy"] for row in model.rep_diagnostics)
    assert all("hard_class_self_refine" not in row["start_strategy"] for row in model.rep_diagnostics)
