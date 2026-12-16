"""Single-marker HLME fitting routines."""

from __future__ import annotations
import re, math, warnings
from copy import deepcopy
from typing import Optional, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from ._core   import FastLCMM
from ._result import FastLCMMResult
from ._spec import validate_formula, validate_fit_controls
from ._selection import (CandidateBank, FitError, posterior_diagnostics,
                         validate_selection_controls, warn_fit)


# ==========================================================
# Internal implementation note
# ==========================================================

def _resolve_single_dtype(dtype):
    """Use double precision for inferential fits unless explicitly overridden."""
    if dtype in (None, "auto", "float64", "double", torch.float64):
        return torch.float64
    if dtype in ("float32", "single", torch.float32):
        return torch.float32
    raise ValueError("dtype must be 'auto', 'float64', or 'float32'")


def _outcome_and_time(fixed: str, df: pd.DataFrame) -> Tuple[str, str]:
    """Extract outcome and time-column names from a simple formula."""
    lhs, rhs = fixed.split("~", 1)
    outcome  = lhs.strip()

    m = re.search(r'poly\s*\(\s*(\w+)', rhs)
    if m:
        return outcome, m.group(1)

    for col in sorted(df.columns, key=len, reverse=True):
        if col in rhs and col != outcome:
            return outcome, col

    for name in ["time","Time","TIME","age","t","hour","visit"]:
        if name in df.columns:
            return outcome, name

    raise ValueError(
        f"Cannot infer the time column from formula {fixed!r}; available columns: {list(df.columns)}")


def _parse_degree(rhs: str) -> int:
    """Infer polynomial degree from R-style formula fragments.

    Supports both `poly(time, 2)` and explicit powers such as
    `time + I(time^2)`, matching the formulas commonly used in R `lcmm`.
    """
    degree = 1
    m = re.search(r'poly\s*\(\s*\w+\s*,\s*(\d+)', rhs)
    if m:
        degree = max(degree, int(m.group(1)))
    for power in re.findall(r'I\s*\(\s*\w+\s*\^\s*(\d+)\s*\)', rhs):
        degree = max(degree, int(power))
    for power in re.findall(r'\b\w+\s*\^\s*(\d+)\b', rhs):
        degree = max(degree, int(power))
    return degree


def _parse_random_slope(random: str) -> bool:
    rhs = random.split("~", 1)[-1].strip()
    return rhs not in ("1", "")


def _parse_cor(cor, default_time_col: str) -> tuple[str | None, str | None]:
    if cor in (None, "", False):
        return None, None
    if isinstance(cor, (tuple, list)) and len(cor) >= 1:
        cor_type = str(cor[0]).upper()
        cor_time = str(cor[1]) if len(cor) > 1 else default_time_col
        return cor_type, cor_time
    s = str(cor).strip()
    m = re.match(r'^(BM|AR)\s*(?:\(\s*([A-Za-z_][A-Za-z0-9_]*)\s*\))?$', s, re.I)
    if not m:
        raise ValueError("cor must be None, 'BM', 'AR', 'BM(time)', or 'AR(time)'")
    return m.group(1).upper(), (m.group(2) or default_time_col)


def _parse_classmb_cols(classmb: str, df: pd.DataFrame) -> List[str]:
    if not classmb:
        return []
    rhs = classmb.split("~", 1)[-1]
    cols = [c.strip() for c in rhs.split("+") if c.strip() != "1"]
    if any(not re.fullmatch(r"[A-Za-z_]\w*", c) or c not in df.columns for c in cols):
        raise ValueError("classmb requires existing column names joined by '+'")
    return cols


# ==========================================================
# Internal implementation note
# ==========================================================

def _prepare(df, subject_col, time_col, outcome_col,
             degree, random_slope, classmb_cols, device,
             y_mean=None, y_std=None, time_scale=None,
             X_override=None, cor_time_col=None, dtype=torch.float32) -> dict:
    """Prepare design matrices, tensors, and scaling metadata."""
    df = (df.dropna(subset=[subject_col, time_col, outcome_col])
            .sort_values([subject_col, time_col])
            .reset_index(drop=True))
    if df.empty:
        raise ValueError("No complete longitudinal observations remain")
    if not np.isfinite(df[[time_col, outcome_col]].to_numpy(dtype=float)).all():
        raise ValueError("Time and outcome must be finite numeric values")
    if classmb_cols:
        grouped = df.groupby(subject_col)[classmb_cols]
        if df[classmb_cols].isna().any().any() or not np.isfinite(df[classmb_cols].to_numpy(dtype=float)).all():
            raise ValueError("classmb covariates must be finite and non-missing")
        if (grouped.nunique() > 1).any().any():
            raise ValueError("classmb covariates must be constant within each subject")
    if cor_time_col and not np.isfinite(df[cor_time_col].to_numpy(dtype=float)).all():
        raise ValueError("Correlation time must be finite and non-missing")

    subjects = df[subject_col].unique()
    N        = len(subjects)
    subj_map = {s: i for i, s in enumerate(subjects)}
    sidx     = df[subject_col].map(subj_map).values.astype(np.int64)

    t_raw = df[time_col].values.astype(np.float64)
    if time_scale is None:
        time_scale = float(t_raw.max()) if t_raw.max() > 0 else 1.0
    t = t_raw / time_scale

    cor_t_raw = (df[cor_time_col].values.astype(np.float64)
                 if cor_time_col else t_raw)

    y_raw = df[outcome_col].values.astype(np.float64)
    if y_mean is None: y_mean = float(y_raw.mean())
    if y_std  is None:
        y_std = float(y_raw.std())
        if y_std < 1e-10: y_std = 1.0
    y = (y_raw - y_mean) / y_std

    # Internal implementation note
    if X_override is not None:
        # Internal implementation note
        X = np.asarray(X_override, dtype=np.float64)
        assert X.shape[0] == len(df),\
            f"X_override has {X.shape[0]} rows but prepared data has {len(df)} rows"
    else:
        # Internal implementation note
        X = np.column_stack([np.ones(len(df))] +
                            [t**d for d in range(1, degree+1)])

    # Internal implementation note
    Z = np.column_stack([np.ones(len(df))] +
                        ([t] if random_slope else []))

    # Class-membership design matrix
    W = None
    if classmb_cols:
        sv = (df.groupby(subject_col)[classmb_cols]
                .first().loc[subjects].values.astype(np.float64))
        W = np.hstack([np.ones((N, 1)), sv])

    def _t(a, dtype_override=None):
        return torch.tensor(a, dtype=dtype_override or dtype).to(device)

    return dict(
        X=_t(X), Z=_t(Z), y=_t(y.reshape(-1)),
        time_obs=_t(t.reshape(-1)),
        cor_time_obs=_t(cor_t_raw.reshape(-1)),
        subject_idx=_t(sidx, dtype_override=torch.long),
        W=_t(W) if W is not None else None,
        N=N, N_obs=len(df),
        subjects=subjects,
        y_mean=y_mean, y_std=y_std,
        time_scale=float(time_scale),
        n_fixed=X.shape[1],
        n_random=Z.shape[1],
        n_classmb=W.shape[1] if W is not None else 0,
    )


def _covariance_original(D, y_std, time_scale):
    scales = np.array([y_std] + ([y_std / time_scale] if D.shape[-1] == 2 else []))
    return np.asarray(D) * scales[:, None] * scales[None, :]


def _score_diagnostics(model, args, score_tol=1e-4):
    """Check the score at the returned state, not at an earlier closure."""
    params = [p for p in model.parameters() if p.requires_grad]
    loss = model(*args)
    grads = torch.autograd.grad(loss, params, allow_unused=True)
    active = [g.detach() for g in grads if g is not None and g.numel()]
    maximum = max((float(g.abs().max()) for g in active), default=0.0)
    finite = bool(torch.isfinite(loss)) and bool(active) and math.isfinite(maximum) and all(bool(torch.isfinite(g).all()) for g in active)
    guards = [f"{name}:{reason}" for name, child in model.named_modules()
              if hasattr(child, "numerical_guard_reasons")
              for reason in child.numerical_guard_reasons()]
    return {"max_abs_score": maximum, "score_tol": score_tol,
            "evaluated_loglik": -float(loss.detach()),
            "raw_score_satisfied": finite and maximum <= score_tol,
            "numerical_guard_active": bool(guards), "numerical_guard_reasons": guards,
            "score_satisfied": finite and maximum <= score_tol and not guards}


def _record_candidate(bank, model, args, posterior_fn, ll, conv, niter, source_rep,
                      ng, min_class_prop, metadata=None):
    """Certify the actual state, then retain only finite normalized posteriors."""
    diagnostic = {'posterior_valid': False, 'class_support_satisfied': False,
                  'min_class_prop': np.nan, 'max_class_prop': np.nan,
                  'score_satisfied': False,
                  'optimizer_error': getattr(model, '_optimization_diagnostics', {}).get('error', '')}
    if not math.isfinite(ll) or not all(bool(torch.isfinite(v).all()) for v in model.state_dict().values()):
        diagnostic['candidate_error'] = 'non-finite likelihood or model state'
        bank.add(float('nan'), None, False, niter, source_rep, diagnostic)
        return diagnostic
    try:
        score = _score_diagnostics(model, args)
        with torch.no_grad():
            support = posterior_diagnostics(posterior_fn().detach().cpu().numpy(), ng, min_class_prop)
        diagnostic.update(score, **support)
        actual_ll = score['evaluated_loglik']
        verified = bool(conv and score['score_satisfied'] and support['posterior_valid'])
        bank.add(actual_ll, deepcopy(model.state_dict()), verified, niter, source_rep,
                 support, {'score': score, **(metadata or {})})
        diagnostic['verified_converged'] = verified
        diagnostic['optimizer_reported_loglik'] = ll
    except Exception as exc:
        diagnostic['candidate_error'] = str(exc)
        bank.add(float('nan'), None, False, niter, source_rep, diagnostic)
    return diagnostic


# ==========================================================
# Internal implementation note
# ==========================================================

def _fit_one(model, tensors, max_iter, tol,
             verbose, rep_idx, n_rep, learning_rate=0.5):
    """Fit one start with LBFGS and return likelihood diagnostics."""
    def _call():
        return (tensors["X"], tensors["Z"], tensors["y"],
                tensors["time_obs"], tensors["subject_idx"],
                tensors["N"], tensors["W"], tensors.get("cor_time_obs"))

    def closure():
        optimizer.zero_grad()
        loss = model(*_call())
        loss.backward()
        return loss

    optimizer = torch.optim.LBFGS(
        [p for p in model.parameters() if p.requires_grad], lr=learning_rate, max_iter=20,
        history_size=20, line_search_fn="strong_wolfe",
        tolerance_grad=1e-6,
        tolerance_change=min(tol, 1e-12) if next(model.parameters()).dtype == torch.float64 else tol)

    prev_ll = -np.inf
    final_ll = -np.inf
    best_state = deepcopy(model.state_dict())
    best_ll = -np.inf
    converged = False
    valid_state = deepcopy(model.state_dict())
    error = ""
    diagnostics = {"score_satisfied": False, "max_abs_score": np.nan,
                   "score_tol": 1e-4, "likelihood_stable": False}
    try:
        with torch.no_grad():
            initial_loglik = float(-model(*_call()).item())
    except FloatingPointError as exc:
        model._optimization_diagnostics = dict(diagnostics, initial_loglik=-np.inf, error=str(exc))
        return -np.inf, False, 0

    for it in range(max_iter):
        try:
            optimizer.step(closure)
            with torch.no_grad():
                loss = model(*_call())
        except Exception as e:
            error = str(e)
            model.load_state_dict(valid_state)
            if verbose:
                print(f"  rep {rep_idx+1:3d} | iter {it+1:4d}"
                      f" | error: {e}")
            break

        ll = -loss.item()
        if not math.isfinite(ll):
            error = "non-finite loglik"
            model.load_state_dict(valid_state)
            break
        valid_state = deepcopy(model.state_dict())
        if ll >= best_ll:
            best_ll = ll
            best_state = deepcopy(valid_state)

        if it > 5 and abs(ll - prev_ll) < tol:
            diagnostics = _score_diagnostics(model, _call())
            diagnostics["likelihood_stable"] = True
            converged = diagnostics["score_satisfied"]
            final_ll  = ll
            if verbose:
                print(f"  rep {rep_idx+1:3d}/{n_rep}"
                      f" | iter {it+1:4d}"
                      f" | loglik {ll:>12.4f} | score_ok={converged}")
            if converged:
                break

        prev_ll  = ll
        final_ll = ll

    if math.isfinite(best_ll):
        model.load_state_dict(best_state)
        final_ll = best_ll
        diagnostics.update(_score_diagnostics(model, _call()))
        converged = converged and diagnostics["score_satisfied"]
    if error:
        converged = False
    if not converged and verbose and math.isfinite(final_ll):
        print(f"  rep {rep_idx+1:3d}/{n_rep}"
              f" | iter {max_iter:4d}"
              f" | loglik {final_ll:>12.4f} | maxiter")

    diagnostics["initial_loglik"] = initial_loglik
    diagnostics["error"] = error
    model._optimization_diagnostics = diagnostics
    return final_ll, converged, it + 1


# ==========================================================
# Internal implementation note
# ==========================================================

def _cpu_random_like(param: torch.Tensor) -> torch.Tensor:
    """Draw from the shared CPU float64 stream, then transfer to `param`."""
    return torch.randn(param.shape, dtype=torch.float64, device="cpu").to(
        dtype=param.dtype, device=param.device)


def _deterministic_1d_groups(scores: np.ndarray, n_groups: int) -> np.ndarray:
    """Cluster subject scores without imposing equal class sizes."""
    values = np.asarray(scores, dtype=float).reshape(-1)
    if n_groups <= 1:
        return np.zeros(values.size, dtype=np.int64)
    if values.size < n_groups:
        raise ValueError("n_groups cannot exceed the number of subject scores")

    centers = [float(np.median(values))]
    for _ in range(1, n_groups):
        distance = np.min(np.abs(values[:, None] - np.asarray(centers)[None, :]), axis=1)
        centers.append(float(values[int(np.argmax(distance))]))
    centers_arr = np.asarray(centers)

    labels = np.zeros(values.size, dtype=np.int64)
    for _ in range(100):
        updated_labels = np.argmin(np.abs(values[:, None] - centers_arr[None, :]), axis=1)
        if np.array_equal(updated_labels, labels) and _ > 0:
            break
        labels = updated_labels
        for group in range(n_groups):
            members = values[labels == group]
            if members.size:
                centers_arr[group] = float(members.mean())

    order = np.argsort(centers_arr)
    relabel = np.empty(n_groups, dtype=np.int64)
    relabel[order] = np.arange(n_groups)
    return relabel[labels]


def _init_random(model: FastLCMM):
    """Initialize parameters from the caller-seeded shared CPU RNG stream."""
    with torch.no_grad():
        model.beta.copy_(0.3 * _cpu_random_like(model.beta))
        nn.init.constant_(model.log_sigma, 0.0)
        nn.init.constant_(model.chol_D,  -0.5)
        if getattr(model, "log_nwg", None) is not None:
            model.log_nwg.copy_(0.15 * _cpu_random_like(model.log_nwg))
        if hasattr(model, "pi_logits"):
            model.pi_logits.copy_(0.5 * _cpu_random_like(model.pi_logits))
        if hasattr(model, "classmb_w"):
            nn.init.zeros_(model.classmb_w)


def _init_from_prev(model: FastLCMM,
                    prev: FastLCMMResult,
                    tensors: dict,
                    y_for_grouping: torch.Tensor | None = None):
    """Initialize a K-class fit from a previous one-class result."""
    ym, ys, ts = (tensors["y_mean"], tensors["y_std"],
                  tensors["time_scale"])
    copy_K = min(prev.ng, model.K)

    with torch.no_grad():
        for k in range(copy_K):
            b = prev.fixef[k]
            model.beta.data[k, 0] = float((b[0] - ym) / ys)
            for d in range(1, min(model.p, len(b))):
                model.beta.data[k, d] = float(b[d] * (ts**d) / ys)
        for k in range(copy_K, model.K):
            nn.init.normal_(model.beta.data[k:k+1], 0, 0.3)
        if prev.ng == 1 and model.K > 1:
            X_np = tensors["X"].detach().cpu().numpy()
            grouping_y = tensors["y"] if y_for_grouping is None else y_for_grouping
            y_np = grouping_y.detach().cpu().numpy()
            sidx_np = tensors["subject_idx"].detach().cpu().numpy()
            N = int(tensors["N"])
            base = model.beta.data[0].detach().cpu().numpy().copy()
            resid = y_np - X_np @ base
            counts = np.bincount(sidx_np, minlength=N).clip(min=1)
            scores = np.bincount(sidx_np, weights=resid, minlength=N) / counts
            subject_group = _deterministic_1d_groups(scores, model.K)
            for k in range(model.K):
                mask = subject_group[sidx_np] == k
                if mask.sum() >= model.p:
                    beta_k, *_ = np.linalg.lstsq(X_np[mask], y_np[mask], rcond=None)
                    model.beta.data[k, :len(beta_k)] = torch.as_tensor(
                        beta_k, dtype=model.beta.dtype, device=model.beta.device)
                else:
                    model.beta.data[k] = torch.as_tensor(
                        base + (k - (model.K - 1) / 2.0) * 0.1,
                        dtype=model.beta.dtype, device=model.beta.device)
        # R's B=random(m1) carries the one-class variance structure into
        # the multi-class fit.  Copy the residual and random-effect
        # variances too; random-slope models are very sensitive to these
        # starting values.
        if getattr(prev, "stderr", None) is not None and len(prev.stderr) > 0:
            sigma_s = max(float(np.asarray(prev.stderr).reshape(-1)[0]) / ys, 1e-6)
            model.log_sigma.data.fill_(math.log(sigma_s))
        if getattr(prev, "ranef_var", None) is not None and np.asarray(prev.ranef_var).size > 0:
            D_orig = np.asarray(prev.ranef_var, dtype=float)[0]
            scales = np.array([ys] + ([ys / ts] if model.q == 2 else []))
            if getattr(prev, "_covariance_time_scale_corrected", False):
                D_s = D_orig / (scales[:, None] * scales[None, :])
            else:
                D_s = D_orig / (ys ** 2)
            eps = 1e-8
            if model.q == 1:
                d0 = max(float(D_s[0, 0]), eps)
                model.chol_D.data[0, 0] = 0.5 * math.log(d0)
            elif model.idiag:
                d0 = max(float(D_s[0, 0]), eps)
                d1 = max(float(D_s[1, 1]), eps)
                model.chol_D.data[0, 0] = 0.5 * math.log(d0)
                model.chol_D.data[0, 1] = 0.5 * math.log(d1)
            else:
                D_s = D_s[:model.q, :model.q] + eps * np.eye(model.q)
                L = np.linalg.cholesky(D_s)
                model.chol_D.data[0, 0] = math.log(max(float(L[0, 0]), eps))
                if model.q == 2:
                    model.chol_D.data[0, 1] = float(L[1, 0])
                    model.chol_D.data[0, 2] = math.log(max(float(L[1, 1]), eps))
        if hasattr(model, "pi_logits"):
            nn.init.constant_(model.pi_logits, 0.0)


# ==========================================================
# Internal implementation note
# ==========================================================

def _destandardize(beta_s, y_mean, y_std, time_scale, degree):
    """Map standardized fixed effects back to the original data scale."""
    b = beta_s.copy()
    for k in range(b.shape[0]):
        b[k, 0] = beta_s[k, 0] * y_std + y_mean
        for d in range(1, min(degree+1, b.shape[1])):
            b[k, d] = beta_s[k, d] * y_std / (time_scale**d)
    return b


# ==========================================================
# Bootstrap SE(V0.5)
# ==========================================================

def _bootstrap_se(df, subject_col, time_col, outcome_col,
                  best_state, tensors, model_cfg,
                  n_bootstrap, max_iter, tol, device, verbose,
                  model_factory=FastLCMM, seed=13):
    """Estimate bootstrap standard errors for fixed effects."""
    required = [subject_col, time_col, outcome_col] + list(model_cfg["classmb_cols"])
    if model_cfg.get("cor_time_col"):
        required.append(model_cfg["cor_time_col"])
    df = df[list(dict.fromkeys(required))].dropna(subset=[subject_col, time_col, outcome_col])
    subject_rows = df.groupby(subject_col, sort=False).indices
    subjects = np.empty(len(subject_rows), dtype=object)
    subjects[:] = list(subject_rows)
    N          = len(subjects)
    boot_betas = []
    rng = np.random.default_rng(seed)
    from scipy.optimize import linear_sum_assignment
    reference = best_state["beta"].detach().cpu().numpy()
    bootstrap_diagnostics = {"requested": n_bootstrap, "seed": seed,
                             "successful": 0, "failures": []}
    model_cfg["bootstrap_diagnostics"] = bootstrap_diagnostics

    for b in range(n_bootstrap):
        if verbose and (b+1) % 50 == 0:
            print(f"  Bootstrap {b+1}/{n_bootstrap} ...")

        boot_subj = rng.choice(subjects, size=N, replace=True)
        bdf = pd.concat([
            df.iloc[subject_rows[s]].assign(
                **{subject_col: f"__bs{i:05d}"})
            for i, s in enumerate(boot_subj)
        ], ignore_index=True)

        try:
            bt = _prepare(
                bdf, subject_col, time_col, outcome_col,
                model_cfg["degree"], model_cfg["random_slope"],
                model_cfg["classmb_cols"], device,
                y_mean=tensors["y_mean"],
                y_std=tensors["y_std"],
                time_scale=tensors["time_scale"],
                cor_time_col=model_cfg.get("cor_time_col"),
                dtype=tensors["y"].dtype)

            bmodel = model_factory(**model_cfg["init_kwargs"]).to(
                device=device, dtype=tensors["y"].dtype)
            bmodel.load_state_dict(best_state)
            if hasattr(bmodel, "configure_constraints"):
                bmodel.configure_constraints()
            if hasattr(bmodel, "link_fn"):
                bmodel.link_fn._range_fitted = True
                bmodel.link_fn._knots_fitted = True

            ll, converged, _ = _fit_one(bmodel, bt, max_iter,
                                tol, False, b, n_bootstrap)

            if math.isfinite(ll) and converged:
                beta = bmodel._latent_beta().detach().cpu().numpy()
                _, order = linear_sum_assignment(((reference[:, None] - beta[None, :]) ** 2).sum(axis=2))
                beta = beta[order].copy()
                if hasattr(bmodel, "configure_constraints"):
                    # Re-anchor contrasts after a label permutation.
                    beta[:, 0] -= beta[0, 0]
                b_orig = _destandardize(
                    beta,
                    tensors["y_mean"], tensors["y_std"],
                    tensors["time_scale"], model_cfg["degree"])
                boot_betas.append(b_orig)
            else:
                bootstrap_diagnostics["failures"].append({"rep": b + 1, "reason": "nonfinite or unconverged fit"})
        except Exception as exc:
            bootstrap_diagnostics["failures"].append({"rep": b + 1, "reason": str(exc)})
            if verbose:
                print(f"  Bootstrap {b+1} failed: {exc}")
            continue

    bootstrap_diagnostics["successful"] = len(boot_betas)
    bootstrap_diagnostics["required_successes"] = max(10, n_bootstrap // 5)
    if len(boot_betas) < max(10, n_bootstrap // 5):
        warnings.warn(
            f"Only {len(boot_betas)} bootstrap fits converged out of {n_bootstrap}; "
            f"standard errors were not returned.")
        return None

    return np.array(boot_betas).std(axis=0, ddof=1)   # [K, p]


# ==========================================================
# Internal implementation note
# ==========================================================

def hlme(
    data:        pd.DataFrame,
    fixed:       str,
    subject:     str,
    ng:          int   = 1,
    mixture:     Optional[str] = None,
    random:      str   = "~ 1",
    classmb:     str   = "",
    nwg:         bool  = True,
    idiag:       bool  = False,
    cor:         Optional[str] = None,
    rep:         int   = 50,
    maxiter:     int   = 200,
    tol:         float = 1e-5,
    B:           Optional[FastLCMMResult] = None,
    device:      str   = "cuda",
    seed:        int   = 13,
    n_bootstrap: int   = 0,
    verbose:     bool  = True,
    dtype:       str   = "auto",
    _X_override: "Optional[np.ndarray]" = None,   # Internal implementation note
    selection_policy: str = 'converged',
    class_support_policy: str = 'warn',
    min_class_prop: float = 0.01,
) -> FastLCMMResult:
    """Fit a single-marker latent class mixed model."""

    validate_fit_controls(ng, rep, maxiter, tol)
    validate_selection_controls(ng, selection_policy, class_support_policy, min_class_prop)
    torch_dtype = _resolve_single_dtype(dtype)
    if isinstance(n_bootstrap, bool) or not isinstance(n_bootstrap, int) or n_bootstrap < 0:
        raise ValueError("n_bootstrap must be a nonnegative integer")
    if _X_override is not None and (n_bootstrap > 0 or B is not None):
        raise ValueError("Spline-time bootstrap and initialization from B are not implemented")

    # Internal implementation note
    dev = torch.device(
        device if (device == "cuda" and
                   torch.cuda.is_available()) else "cpu")

    if verbose:
        if dev.type == "cuda":
            name = torch.cuda.get_device_name(0)
            mem  = torch.cuda.get_device_properties(0
                   ).total_memory / 1e9
            print(f"\n-- fastlcmm::hlme -- GPU: {name} ({mem:.1f}GB)")
        else:
            print("\n-- fastlcmm::hlme -- Device: CPU")
        print(f"   ng={ng}, rep={rep}, maxiter={maxiter},"
              f" nwg={nwg}, bootstrap={n_bootstrap}")

    # Internal implementation note
    outcomes, time_col, degree, rand_sl = validate_formula(fixed, mixture, random, data, ng)
    if len(outcomes) != 1:
        raise ValueError("hlme requires exactly one outcome")
    outcome_col = outcomes[0]
    cmb_cols  = _parse_classmb_cols(classmb, data)
    cor_type, cor_time_col = _parse_cor(cor, time_col)
    if cor_time_col is not None and cor_time_col not in data.columns:
        raise ValueError(f"Unable to find time variable from cor in data: {cor_time_col}")

    if verbose:
        q_str = "intercept+slope" if rand_sl else "intercept"
        print(f"   outcome={outcome_col}, time={time_col},"
              f" degree={degree}, random={q_str}")
        if cmb_cols:
            print(f"   classmb cols: {cmb_cols}")

    # Internal implementation note
    tens = _prepare(data, subject, time_col, outcome_col,
                    degree, rand_sl, cmb_cols, dev,
                    X_override=_X_override,
                    cor_time_col=cor_time_col, dtype=torch_dtype)

    p  = tens["n_fixed"]
    q  = tens["n_random"]
    N  = tens["N"]
    mb = tens["n_classmb"]

    if verbose:
        print(f"   N={N}, N_obs={tens['N_obs']},"
              f" p={p}, q={q}, classmb_dim={mb}")

    # Internal implementation note
    init_kw  = dict(K=ng, p=p, q=q, nwg=nwg, idiag=idiag, n_classmb=mb, cor=cor_type)
    model_cfg = dict(
        degree=degree, random_slope=rand_sl,
        classmb_cols=cmb_cols, init_kwargs=init_kw, cor_time_col=cor_time_col)

    # Internal implementation note
    total_rep   = 1 if ng <= 1 else rep + (1 if B is not None else 0)
    bank = CandidateBank(selection_policy, class_support_policy)
    rep_logliks = []
    rep_diagnostics = []

    if verbose:
        print(f"\n   Running {total_rep} reps ...")

    torch.manual_seed(int(seed))
    for r in range(total_rep):
        model = FastLCMM(**init_kw).to(device=dev, dtype=torch_dtype)

        if r == rep and B is not None:
            _init_from_prev(model, B, tens)
            if verbose:
                print(f"  rep {r+1:3d}/{total_rep}"
                      f" | init from B (K={B.ng})")
        else:
            _init_random(model)

        ll, conv, nit = _fit_one(
            model, tens, maxiter, tol, verbose, r, total_rep)

        args = (tens["X"], tens["Z"], tens["y"], tens["time_obs"], tens["subject_idx"], N, tens["W"], tens.get("cor_time_obs"))
        certified = _record_candidate(bank, model, args, lambda: model.posterior_probs(*args),
                                      ll, conv, nit, r+1, ng, min_class_prop)
        rep_logliks.append(certified.get('evaluated_loglik', -np.inf))
        rep_diagnostics.append(dict(getattr(model, '_optimization_diagnostics', {}),
                                    loglik=ll, conv=conv, niter=nit, **certified))

    chosen, selection_status, constraint_satisfied = bank.choose()
    best_ll, best_state = chosen.loglik, chosen.state
    best_conv, best_niter = chosen.converged, chosen.niter

    # Internal implementation note
    bm = FastLCMM(**init_kw).to(device=dev, dtype=torch_dtype)
    bm.load_state_dict(best_state)
    bm.eval()

    with torch.no_grad():
        pi_raw   = bm._pi(N, tens["W"], dev).cpu().numpy()
        beta_raw = bm.beta.cpu().numpy()                    # [K, p]
        sig_raw  = torch.exp(bm.log_sigma).cpu().numpy()   # [K] or [1]

        rv_list = []
        for k in range(ng):
            if q == 1:
                rv_list.append(np.array([[
                    float(bm._d2(k).cpu()) * tens["y_std"]**2]]))
            else:
                rv_list.append(
                    _covariance_original(bm._D2x2(k).cpu().numpy(), tens["y_std"], tens["time_scale"]))
        ranef_var = np.stack(rv_list)                       # [K,q,q]

        pprob_t  = bm.posterior_probs(
            tens["X"], tens["Z"], tens["y"],
            tens["time_obs"], tens["subject_idx"],
            N, tens["W"], tens.get("cor_time_obs"))
        pprob_np = pprob_t.cpu().numpy()                    # [N, K]

    ym, ys, ts = tens["y_mean"], tens["y_std"], tens["time_scale"]
    beta_orig = _destandardize(beta_raw, ym, ys, ts, degree)
    if _X_override is not None:
        beta_orig = beta_raw * ys
        if np.allclose(tens["X"][:, 0].detach().cpu().numpy(), 1.0):
            beta_orig[:, 0] += ym
        else:
            # A B-spline basis partitions unity across all columns.
            beta_orig += ym
    sig_orig  = sig_raw * ys
    if len(sig_orig) == 1:
        sig_orig = np.repeat(sig_orig, ng)

    pi_global = pi_raw.mean(axis=0) if pi_raw.ndim == 2 else pi_raw

    # Internal implementation note
    n_pi    = (ng-1) * mb if mb > 0 else ng-1
    n_beta  = ng * p
    n_sigma = 1
    n_D     = q if idiag else q * (q+1) // 2
    n_nwg   = ng - 1 if nwg and ng > 1 else 0
    n_cor   = 0 if cor_type is None else (1 if cor_type == "BM" else 2)
    npm     = n_pi + n_beta + n_sigma + n_D + n_nwg + n_cor
    loglik_original = best_ll - tens["N_obs"] * math.log(ys)
    bic     = -2 * loglik_original + npm * math.log(N)
    aic     = -2 * loglik_original + 2 * npm

    assigned = pprob_np.argmax(axis=1)
    avg_pp   = float(pprob_np.max(axis=1).mean())

    # Internal implementation note
    pprob_df = pd.DataFrame(
        pprob_np,
        columns=[f"prob_class{k+1}" for k in range(ng)])
    pprob_df.insert(0, "subject_id", tens["subjects"])
    pprob_df.insert(1, "class", assigned + 1)

    if verbose:
        print(f"\n-- Best --  loglik={loglik_original:.4f}"
              f"  BIC={bic:.4f}"
              f"  {'converged' if best_conv else 'not converged'} ({best_niter} iters)")
        for k in range(ng):
            n_k = int((assigned==k).sum())
            print(f"   Class {k+1}: pi={pi_global[k]:.3f}  n={n_k}")

    # -- Bootstrap SE --------------------------------------
    fixef_se = None
    if n_bootstrap > 0 and best_conv:
        if verbose:
            print(f"\n   Bootstrap SE (B={n_bootstrap}) ...")
        fixef_se = _bootstrap_se(
            data, subject, time_col, outcome_col,
            best_state, tens, model_cfg,
            n_bootstrap, 50, tol, dev, verbose, seed=seed)

    # Internal implementation note
    diagnostics = bank.report(chosen, selection_status, constraint_satisfied, chosen.metadata['score'])
    diagnostics['min_class_prop_threshold'] = float(min_class_prop)
    diagnostics['bootstrap_skipped_unconverged'] = bool(n_bootstrap > 0 and not best_conv)
    result = FastLCMMResult(
        fit_diagnostics=diagnostics,
        ng=ng, loglik=loglik_original, BIC=bic, AIC=aic,
        npm=npm, conv=1 if best_conv else 2,
        niter=best_niter,
        fixef=beta_orig, fixef_se=fixef_se,
        stderr=sig_orig, ranef_var=ranef_var,
        proportions=pi_global,
        pprob=pprob_df,
        assigned_class=assigned,
        subject_ids=tens["subjects"],
        avg_postprob=avg_pp,
        rep_logliks=rep_logliks,
        n_subjects=N, n_obs=tens["N_obs"],
        fixed_formula=fixed, mixture_formula=mixture,
        random_formula=random, classmb_formula=classmb,
        _y_mean=ym, _y_std=ys, _time_scale=ts,
        _degree=degree, _n_fixed=p,
    )
    result._cor = cor_type
    result._cor_time_col = cor_time_col
    result._model_kind = "hlme"
    result._model_config = init_kw
    result._model_state = {name: value.detach().cpu().clone() for name, value in bm.state_dict().items()}
    result._loglik_scaled = best_ll
    result._loglik_scale = "original"
    result._covariance_time_scale_corrected = True
    result.rep_diagnostics = rep_diagnostics
    result.bootstrap_diagnostics = model_cfg.get("bootstrap_diagnostics", {})
    result.optimization_notes = {
        **diagnostics,
        "seed": int(seed),
        "seed_strategy": "single_cpu_rng_stream",
        "rep": int(rep),
        "maxiter": int(maxiter),
    }

    if verbose:
        result.summary()

    warn_fit(diagnostics, 'hlme')
    return result


# ==========================================================
# Spline basis handling
# ==========================================================

def hlme_spline(
    data:        "pd.DataFrame",
    fixed:       str,
    subject:     str,
    ng:          int   = 1,
    mixture:     str   = "",
    random:      str   = "~ 1",
    classmb:     str   = "",
    nwg:         bool  = True,
    idiag:       bool  = False,
    cor:         Optional[str] = None,
    rep:         int   = 50,
    maxiter:     int   = 200,
    tol:         float = 1e-5,
    B                  = None,
    device:      str   = "cuda",
    n_bootstrap: int   = 0,
    verbose:     bool  = True,
    selection_policy: str = 'converged',
    class_support_policy: str = 'warn',
    min_class_prop: float = .01,
):
    """Fit an HLME model with spline-expanded time effects."""
    from ._spline import SplineBasis, parse_spline_spec

    # Internal implementation note
    fixed_rhs   = fixed.split("~", 1)[-1].strip()
    mix_rhs     = mixture.split("~", 1)[-1].strip() if mixture else ""
    spline_spec = (parse_spline_spec(fixed_rhs) or
                   parse_spline_spec(mix_rhs))

    if spline_spec is None:
        # Internal implementation note
        return hlme(data, fixed, subject, ng,
                    mixture or None, random, classmb,
                    nwg=nwg, idiag=idiag, cor=cor, rep=rep, maxiter=maxiter,
                    tol=tol, B=B, device=device,
                    n_bootstrap=n_bootstrap, verbose=verbose, selection_policy=selection_policy,
                    class_support_policy=class_support_policy, min_class_prop=min_class_prop)

    if not re.fullmatch(r"(?:ns|bs)\([^()]+\)", re.sub(r"\s+", "", fixed_rhs)):
        raise ValueError("Spline fixed effects must consist of one ns(...) or bs(...) term")
    if ng > 1 and mix_rhs and re.sub(r"\s+", "", mix_rhs) != re.sub(r"\s+", "", fixed_rhs):
        raise ValueError("Spline mixture must contain the same complete spline basis as fixed")
    if n_bootstrap > 0 or B is not None:
        raise ValueError("Spline-time bootstrap and initialization from B are not implemented")

    time_col   = spline_spec["time_col"]
    outcome    = fixed.split("~")[0].strip()
    sb = SplineBasis(spline_spec["method"],
                     spline_spec["df"],
                     spline_spec["degree"])

    # Internal implementation note
    data_sorted = (data
                   .dropna(subset=[subject, time_col, outcome])
                   .sort_values([subject, time_col])
                   .reset_index(drop=True))

    # Internal implementation note
    t_vals = data_sorted[time_col].values.astype(float)
    sb.fit(t_vals)
    X_spline = sb.transform(t_vals)          # [N_obs, n_spline_cols]

    if verbose:
        print(f"  Spline basis: {spline_spec['method'].upper()}"
              f"(df={spline_spec['df']}) \u2192 "
              f"{X_spline.shape[1]} columns")

    # Formula parsing
    # Internal implementation note
    fixed_placeholder   = f"{outcome} ~ {time_col}"
    mixture_placeholder = f"~ {time_col}" if mixture else None

    # Internal implementation note
    result = hlme(
        data_sorted,
        fixed         = fixed_placeholder,
        subject       = subject,
        ng            = ng,
        mixture       = mixture_placeholder,
        random        = random,
        classmb       = classmb,
        nwg           = nwg,
        idiag         = idiag,
        cor           = cor,
        rep           = rep,
        maxiter       = maxiter,
        tol           = tol,
        B             = B,
        device        = device,
        n_bootstrap   = n_bootstrap,
        verbose       = verbose,
        selection_policy=selection_policy, class_support_policy=class_support_policy,
        min_class_prop=min_class_prop,
        _X_override   = X_spline,         # Internal implementation note
    )

    # Internal implementation note
    result.fixed_formula   = fixed
    result.mixture_formula = mixture
    result._spline_basis   = sb
    result._time_col       = time_col

    return result
