"""Small fitting smoke tests for the migrated single-outcome core."""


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
