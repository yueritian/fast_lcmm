"""Small fitting smoke tests for the migrated single-outcome core."""


def test_deterministic_start_groups_allow_unequal_class_sizes():
    import numpy as np

    from fast_lcmm._fit import _deterministic_1d_groups

    scores = np.concatenate([
        np.linspace(-20.4, -19.6, 30),
        np.linspace(-10.4, -9.6, 25),
        np.linspace(-0.4, 0.4, 20),
        np.linspace(9.6, 10.4, 15),
        np.linspace(19.6, 20.4, 10),
    ])
    groups = _deterministic_1d_groups(scores, 5)

    assert np.bincount(groups).tolist() == [30, 25, 20, 15, 10]


def test_hlme_small_fit_runs_on_cpu():
    from fast_lcmm import hlme, simulate_lcmm

    data = simulate_lcmm(n_subjects=30, n_timepoints=4, n_classes=2, seed=20260613)
    result = hlme(
        data,
        fixed="Y ~ Time",
        subject="ID",
        ng=1,
        random="~ 1",
        rep=1,
        maxiter=20,
        device="cpu",
        verbose=False,
    )

    assert result.ng == 1
    assert result.n_subjects > 0
    assert result.n_obs > 0
    assert result.pprob is not None
    assert result.BIC == result.BIC


def test_single_marker_repeated_starts_use_exposed_cpu_seed_stream():
    import numpy as np

    from fast_lcmm import hlme, lcmm, simulate_lcmm

    data = simulate_lcmm(n_subjects=18, n_timepoints=3, n_classes=2, seed=20260718)
    common = dict(
        data=data,
        fixed="Y ~ Time",
        subject="ID",
        ng=2,
        random="~ 1",
        mixture="~ Time",
        rep=2,
        maxiter=8,
        device="cpu",
        verbose=False,
    )

    for fitter in (hlme, lcmm):
        first = fitter(seed=101, **common)
        repeated = fitter(seed=101, **common)
        changed = fitter(seed=102, **common)

        np.testing.assert_allclose(first.rep_logliks, repeated.rep_logliks, rtol=0, atol=0)
        # Distinct starts may correctly converge to the same maximum.
        initial = [row["initial_loglik"] for row in first.rep_diagnostics]
        repeated_initial = [row["initial_loglik"] for row in repeated.rep_diagnostics]
        changed_initial = [row["initial_loglik"] for row in changed.rep_diagnostics]
        np.testing.assert_allclose(initial, repeated_initial, rtol=0, atol=0)
        assert not np.allclose(initial, changed_initial, rtol=0, atol=1e-8)
        assert first.optimization_notes["seed"] == 101
        assert first.optimization_notes["seed_strategy"] == "single_cpu_rng_stream"


def test_lcmm_matches_r_estimated_prior_parameter_count_without_classmb():
    from fast_lcmm import lcmm, simulate_lcmm

    data = simulate_lcmm(n_subjects=24, n_timepoints=4, n_classes=3, seed=20260719)
    result = lcmm(
        data,
        fixed="Y ~ Time",
        subject="ID",
        ng=3,
        random="~ 1",
        mixture="~ Time",
        link="linear",
        rep=1,
        maxiter=8,
        device="cpu",
        seed=20260719,
        verbose=False,
    )

    # Two estimated prior contrasts, five free fixed effects (the first
    # latent intercept is zero), one random variance and two link parameters.
    assert result.npm == 10
