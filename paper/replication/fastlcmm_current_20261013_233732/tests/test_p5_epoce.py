def test_epoce_and_diffepoce_smoke():
    from fast_lcmm import Diffepoce, epoce, hlme, simulate_lcmm

    df = simulate_lcmm(n_subjects=50, n_timepoints=4, n_classes=2, seed=20260613)
    train = df[df["ID"] <= 35]
    test = df[df["ID"] > 35]

    m1 = hlme(
        train,
        "Y ~ Time",
        subject="ID",
        ng=1,
        random="~ 1",
        rep=1,
        maxiter=3,
        device="cpu",
        verbose=False,
    )
    m2 = hlme(
        train,
        "Y ~ Time",
        mixture="~ Time",
        subject="ID",
        ng=2,
        random="~ 1",
        rep=1,
        maxiter=3,
        device="cpu",
        verbose=False,
    )

    e1 = epoce(m1, train, test, "ID", "Time", "Y", cv=0)
    e2 = epoce(m2, train, test, "ID", "Time", "Y", cv=0)
    diff = Diffepoce(e1, e2, "k1", "k2")

    assert e1["method"] == "marginal_gaussian_loglik"
    assert e1["n_subjects"] > 0
    assert e1["n_obs"] > 0
    assert "diff_b_minus_a" in diff.columns
    assert diff.loc[0, "preferred"] in {"k1", "k2"}
