from __future__ import annotations

import math


def original_scale_loglik(model) -> float:
    """Convert fastlcmm scaled-y loglik to the original response scale."""
    if getattr(model, "_loglik_scale", None) == "original":
        return float(model.loglik)
    y_std = float(getattr(model, "_y_std", 1.0) or 1.0)
    n_obs = int(getattr(model, "n_obs", 0) or 0)
    return float(model.loglik) - n_obs * math.log(y_std)


def original_scale_bic(model) -> float:
    ll = original_scale_loglik(model)
    npm = int(getattr(model, "npm"))
    n_subjects = int(getattr(model, "n_subjects"))
    return -2 * ll + npm * math.log(n_subjects)

