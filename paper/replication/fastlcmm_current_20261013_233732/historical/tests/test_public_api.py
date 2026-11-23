"""Smoke tests for the public API."""

from pathlib import Path
import tomllib


def test_public_single_outcome_api_imports():
    import fast_lcmm

    metadata = tomllib.loads(
        (Path(__file__).parents[1] / "pyproject.toml").read_text(encoding="utf-8")
    )
    assert fast_lcmm.__version__ == metadata["project"]["version"]
    assert callable(fast_lcmm.hlme)
    assert callable(fast_lcmm.lcmm)
    assert callable(fast_lcmm.multlcmm)


def test_public_submodule_aliases():
    from fast_lcmm.models import hlme, lcmm, multlcmm
    from fast_lcmm.links import BetaLink, ThresholdsLink
    from fast_lcmm.postfit import adjusted_rand_index

    assert callable(hlme)
    assert callable(lcmm)
    assert callable(multlcmm)
    assert BetaLink is not None
    assert ThresholdsLink is not None
    assert adjusted_rand_index([0, 1], [0, 1]) == 1.0

