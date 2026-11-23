"""Reconstruct the exact saved model, including links and nuisance parameters."""
from __future__ import annotations

import torch


def restore_model(result, device="cpu", dtype=None):
    kind = getattr(result, "_model_kind", None)
    config = getattr(result, "_model_config", None)
    state = getattr(result, "_model_state", None)
    if not kind or not config or not state:
        raise ValueError(
            "This result does not contain a complete fitted model state. "
            "Use the archived analysis for old results; fit with the updated engine "
            "when rerunning is authorized."
        )
    if kind == "hlme":
        from ._core import FastLCMM
        model = FastLCMM(**config)
    elif kind == "lcmm":
        from ._lcmm import FastLCMMLink
        model = FastLCMMLink(**config)
    elif kind == "multlcmm":
        from ._multlcmm import CommonLatentProcessLCMM
        model = CommonLatentProcessLCMM(**config)
    else:
        raise ValueError(f"Unsupported model kind {kind!r}")
    dtype = dtype or state["beta"].dtype
    model.to(device=device, dtype=dtype)
    model.load_state_dict(state)
    links = [model.link_fn] if hasattr(model, "link_fn") else list(getattr(model, "link_fns", []))
    for link in links:
        if hasattr(link, "_range_fitted"):
            link._range_fitted = True
        if hasattr(link, "_knots_fitted"):
            link._knots_fitted = True
    model.eval()
    return model


def prepare_single(result, data, subject, device="cpu", dtype=None):
    from ._fit import _prepare, _parse_classmb_cols
    from ._spec import validate_formula
    model = restore_model(result, device, dtype)
    _, time_col, degree, rand_sl = validate_formula(
        result.fixed_formula, result.mixture_formula, result.random_formula, data, result.ng
    ) if not hasattr(result, "_spline_basis") else (
        None, result._time_col, result._degree, result._model_config["q"] == 2
    )
    outcome = result.fixed_formula.split("~", 1)[0].strip()
    work = data.copy()
    categories = getattr(result, "_category_values", None)
    if categories is not None:
        mapping = {v: i for i, v in enumerate(categories)}
        if not work[outcome].dropna().isin(categories).all():
            raise ValueError("New ordinal outcomes contain categories absent from the fitted model")
        work[outcome] = work[outcome].map(mapping)
    basis = getattr(result, "_spline_basis", None)
    override = None
    if basis is not None:
        clean = work.dropna(subset=[subject, time_col, outcome]).sort_values([subject, time_col])
        override = basis.transform(clean[time_col].to_numpy(float))
    tensors = _prepare(
        work, subject, time_col, outcome, degree, rand_sl,
        _parse_classmb_cols(result.classmb_formula, work), torch.device(device),
        y_mean=result._y_mean, y_std=result._y_std, time_scale=result._time_scale,
        X_override=override, cor_time_col=getattr(result, "_cor_time_col", None),
        dtype=model.beta.dtype,
    )
    for name, value in tensors.items():
        if isinstance(value, torch.Tensor) and value.is_floating_point():
            tensors[name] = value.to(dtype=model.beta.dtype)
    args = (tensors["X"], tensors["Z"], tensors["y"], tensors["time_obs"],
            tensors["subject_idx"], tensors["N"], tensors["W"], tensors.get("cor_time_obs"))
    return model, tensors, args
