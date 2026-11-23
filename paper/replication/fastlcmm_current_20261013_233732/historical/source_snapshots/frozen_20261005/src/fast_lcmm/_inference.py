"""Observed-information inference with connected, identified parameters."""
from __future__ import annotations

import numpy as np
import torch

from ._state import prepare_single


def fixed_effect_covariance(result, data, subject):
    if getattr(result, "_model_kind", None) not in {"hlme", "lcmm"}:
        raise ValueError("Fixed-effect Hessian inference supports saved single-outcome models")
    model, tensors, args = prepare_single(result, data, subject, dtype=torch.float64)
    if result.conv != 1:
        raise ValueError("Observed-information inference requires a converged fit")
    bases = {name: p.detach().clone() for name, p in model.named_parameters()}
    if "pi_logits" in bases:
        bases["pi_logits"] -= bases["pi_logits"][-1].clone()
    specs, pieces, offset = [], [], 0
    beta_positions = np.full(model.beta.shape, -1, dtype=int)
    for name, param in model.named_parameters():
        mask = torch.full(param.shape, param.requires_grad, dtype=torch.bool)
        if name == "pi_logits":
            mask[-1] = False
        if name == "beta" and result._model_kind == "lcmm":
            mask[0, 0] = False
        indices = mask.reshape(-1).nonzero().reshape(-1)
        if not indices.numel():
            continue
        count = indices.numel()
        specs.append((name, indices, offset, count))
        pieces.append(bases[name].reshape(-1)[indices])
        if name == "beta":
            beta_positions.reshape(-1)[indices.numpy()] = np.arange(offset, offset + count)
        offset += count
    if offset > 256:
        raise ValueError("Observed-information calculation is bounded to 256 free parameters")
    flat = torch.cat(pieces).requires_grad_(True)

    def loss_flat(values):
        parameters = dict(bases)
        for name, indices, start, count in specs:
            # scatter returns a new differentiable tensor; never copy through .data.
            parameters[name] = bases[name].reshape(-1).scatter(
                0, indices, values[start:start + count]
            ).reshape(bases[name].shape)
        return torch.func.functional_call(model, parameters, args)

    information = torch.autograd.functional.hessian(loss_flat, flat).detach().numpy()
    information = 0.5 * (information + information.T)
    if not np.isfinite(information).all():
        raise ValueError("Observed information contains non-finite values")
    eigenvalues = np.linalg.eigvalsh(information)
    largest = float(eigenvalues[-1])
    if largest <= 0 or eigenvalues[0] <= max(1e-10, largest * 1e-10):
        raise ValueError("Observed information is singular, indefinite or poorly conditioned")
    covariance = np.linalg.inv(information)
    positions = beta_positions.reshape(-1)
    beta_cov = np.zeros((positions.size, positions.size))
    active = np.flatnonzero(positions >= 0)
    beta_cov[np.ix_(active, active)] = covariance[np.ix_(positions[active], positions[active])]
    if hasattr(result, "_spline_basis"):
        scales = np.full(model.beta.shape[1], result._y_std)
    else:
        scales = result._y_std / result._time_scale ** np.arange(model.beta.shape[1])
    scales = np.tile(scales, result.ng)
    return beta_cov * scales[:, None] * scales[None, :]


def predict_locations(result, newdata, subject_col, time_col, outcome=None):
    """Fixed-effect locations; nonlinear inverse links are not marginal means."""
    if not {subject_col, time_col}.issubset(newdata.columns):
        raise ValueError("newdata requires subject and time columns")
    time = newdata[time_col].to_numpy(float)
    if not np.isfinite(time).all():
        raise ValueError("Prediction times must be finite")
    import pandas as pd
    K = result.ng
    ids = newdata[subject_col].to_numpy()
    known = result.pprob.set_index("subject_id").reindex(ids)
    probabilities = known[[f"prob_class{k+1}" for k in range(K)]].to_numpy(float)
    unseen = np.isnan(probabilities).any(axis=1)
    probabilities[unseen] = np.asarray(result.proportions)
    assignments = known["class"].fillna(-1).to_numpy(int)
    kind = getattr(result, "_model_kind", "hlme")
    model = None
    if kind != "hlme" or result.classmb_formula:
        from ._state import restore_model
        model = restore_model(result)
    if kind != "multlcmm" and result.classmb_formula and unseen.any():
        from ._fit import _parse_classmb_cols
        cols = _parse_classmb_cols(result.classmb_formula, newdata)
        W = np.column_stack([np.ones(len(newdata))] + [newdata[c].to_numpy(float) for c in cols])
        if not np.isfinite(W).all():
            raise ValueError("Prediction classmb covariates must be finite")
        with torch.no_grad():
            priors = model._pi(len(newdata), torch.as_tensor(W, dtype=model.beta.dtype), torch.device("cpu"))
        prior_values = priors.numpy()
        probabilities[unseen] = prior_values if priors.ndim == 1 else prior_values[unseen]
    basis = getattr(result, "_spline_basis", None)
    if kind == "multlcmm":
        X = np.column_stack([np.ones(len(time))] + [(time / result._time_scale) ** d for d in range(1, result._degree + 1)])
        latent = X @ result.latent_fixef.T
        markers = result.outcomes if outcome is None else [outcome]
        if any(marker not in result.outcomes for marker in markers):
            raise ValueError("Unknown outcome for multivariate prediction")
        predictions = []
        for marker in markers:
            index = result.outcomes.index(marker)
            link = model.link_fns[index]
            if model.link_names[index] == "thresholds":
                raise ValueError("Ordinal predictions require category probabilities; currently unsupported")
            with torch.no_grad():
                values = link.inverse(torch.as_tensor(latent.reshape(-1), dtype=model.beta.dtype)).numpy().reshape(latent.shape)
            predictions.append((marker, values))
    else:
        X = basis.transform(time) if basis is not None else np.column_stack(
            [np.ones(len(time))] + [time ** d for d in range(1, result._degree + 1)]
        )
        values = X @ result.fixef.T
        if kind == "lcmm":
            if model.link_name == "thresholds":
                raise ValueError("Ordinal predictions require category probabilities; currently unsupported")
            with torch.no_grad():
                values = model.link_fn.inverse(torch.as_tensor(values.reshape(-1), dtype=model.beta.dtype)).numpy().reshape(values.shape)
        predictions = [(None, values)]
    frames = []
    for marker, values in predictions:
        frame = pd.DataFrame({"subject_id": ids, "time": time, "class": assignments})
        if marker is not None:
            frame["outcome"] = marker
        for k in range(K):
            frame[f"pred_class{k+1}"] = values[:, k]
        frame["pred"] = (values * probabilities).sum(axis=1)
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)
