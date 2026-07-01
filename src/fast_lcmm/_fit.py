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


# ══════════════════════════════════════════════════════════
# Internal implementation note
# ══════════════════════════════════════════════════════════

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
    return [c for c in re.split(r'[+\s]+', rhs.strip())
            if c and c in df.columns]


# ══════════════════════════════════════════════════════════
# Internal implementation note
# ══════════════════════════════════════════════════════════

def _prepare(df, subject_col, time_col, outcome_col,
             degree, random_slope, classmb_cols, device,
             y_mean=None, y_std=None, time_scale=None,
             X_override=None, cor_time_col=None) -> dict:
    """Prepare design matrices, tensors, and scaling metadata."""
    df = (df.dropna(subset=[subject_col, time_col, outcome_col])
            .sort_values([subject_col, time_col])
            .reset_index(drop=True))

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

    def _t(a, dtype=torch.float32):
        return torch.tensor(a, dtype=dtype).to(device)

    return dict(
        X=_t(X), Z=_t(Z), y=_t(y.reshape(-1)),
        time_obs=_t(t.reshape(-1)),
        cor_time_obs=_t(cor_t_raw.reshape(-1)),
        subject_idx=_t(sidx, dtype=torch.long),
        W=_t(W) if W is not None else None,
        N=N, N_obs=len(df),
        subjects=subjects,
        y_mean=y_mean, y_std=y_std,
        time_scale=float(time_scale),
        n_fixed=X.shape[1],
        n_random=Z.shape[1],
        n_classmb=W.shape[1] if W is not None else 0,
    )


# ══════════════════════════════════════════════════════════
# Internal implementation note
# ══════════════════════════════════════════════════════════

def _fit_one(model, tensors, max_iter, tol,
             verbose, rep_idx, n_rep):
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
        model.parameters(), lr=0.5, max_iter=20,
        history_size=20, line_search_fn="strong_wolfe",
        tolerance_grad=1e-6, tolerance_change=tol)

    prev_ll = -np.inf
    final_ll = -np.inf
    converged = False

    for it in range(max_iter):
        try:
            optimizer.step(closure)
            with torch.no_grad():
                loss = model(*_call())
        except Exception as e:
            if verbose:
                print(f"  rep {rep_idx+1:3d} | iter {it+1:4d}"
                      f" | error: {e}")
            break

        ll = -loss.item()
        if not math.isfinite(ll): break

        if it > 5 and abs(ll - prev_ll) < tol:
            converged = True
            final_ll  = ll
            if verbose:
                print(f"  rep {rep_idx+1:3d}/{n_rep}"
                      f" | iter {it+1:4d}"
                      f" | loglik {ll:>12.4f} | ✓")
            break

        prev_ll  = ll
        final_ll = ll

    if not converged and verbose and math.isfinite(final_ll):
        print(f"  rep {rep_idx+1:3d}/{n_rep}"
              f" | iter {max_iter:4d}"
              f" | loglik {final_ll:>12.4f} | maxiter")

    return final_ll, converged, it + 1


# ══════════════════════════════════════════════════════════
# Internal implementation note
# ══════════════════════════════════════════════════════════

def _init_random(model: FastLCMM, seed: int):
    """Initialize model parameters from a reproducible random seed."""
    torch.manual_seed(seed)
    with torch.no_grad():
        nn.init.normal_(model.beta,      mean=0, std=0.3)
        nn.init.constant_(model.log_sigma, 0.0)
        nn.init.constant_(model.chol_D,  -0.5)
        if getattr(model, "log_nwg", None) is not None:
            nn.init.normal_(model.log_nwg, mean=0.0, std=0.15)
        if hasattr(model, "pi_logits"):
            nn.init.normal_(model.pi_logits, mean=0, std=0.5)
        if hasattr(model, "classmb_w"):
            nn.init.zeros_(model.classmb_w)


def _init_from_prev(model: FastLCMM,
                    prev: FastLCMMResult,
                    tensors: dict):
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
            y_np = tensors["y"].detach().cpu().numpy()
            sidx_np = tensors["subject_idx"].detach().cpu().numpy()
            N = int(tensors["N"])
            base = model.beta.data[0].detach().cpu().numpy().copy()
            resid = y_np - X_np @ base
            counts = np.bincount(sidx_np, minlength=N).clip(min=1)
            scores = np.bincount(sidx_np, weights=resid, minlength=N) / counts
            order = np.argsort(scores)
            subject_group = np.zeros(N, dtype=np.int64)
            for k, chunk in enumerate(np.array_split(order, model.K)):
                subject_group[chunk] = k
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


# ══════════════════════════════════════════════════════════
# Internal implementation note
# ══════════════════════════════════════════════════════════

def _destandardize(beta_s, y_mean, y_std, time_scale, degree):
    """Map standardized fixed effects back to the original data scale."""
    b = beta_s.copy()
    for k in range(b.shape[0]):
        b[k, 0] = beta_s[k, 0] * y_std + y_mean
        for d in range(1, min(degree+1, b.shape[1])):
            b[k, d] = beta_s[k, d] * y_std / (time_scale**d)
    return b


# ══════════════════════════════════════════════════════════
# Bootstrap SE（V0.5）
# ══════════════════════════════════════════════════════════

def _bootstrap_se(df, subject_col, time_col, outcome_col,
                  best_state, tensors, model_cfg,
                  n_bootstrap, max_iter, tol, device, verbose):
    """Estimate bootstrap standard errors for fixed effects."""
    subjects   = df[subject_col].unique()
    N          = len(subjects)
    boot_betas = []

    for b in range(n_bootstrap):
        if verbose and (b+1) % 50 == 0:
            print(f"  Bootstrap {b+1}/{n_bootstrap} ...")

        boot_subj = np.random.choice(subjects, size=N, replace=True)
        bdf = pd.concat([
            df[df[subject_col]==s].copy().assign(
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
                time_scale=tensors["time_scale"])

            bmodel = FastLCMM(**model_cfg["init_kwargs"]).to(device)
            bmodel.load_state_dict(best_state)

            ll, _, _ = _fit_one(bmodel, bt, max_iter,
                                tol, False, b, n_bootstrap)

            if math.isfinite(ll):
                b_orig = _destandardize(
                    bmodel.beta.detach().cpu().numpy(),
                    tensors["y_mean"], tensors["y_std"],
                    tensors["time_scale"], model_cfg["degree"])
                boot_betas.append(b_orig)
        except Exception:
            continue

    if len(boot_betas) < max(10, n_bootstrap // 5):
        warnings.warn(
            f"Only {len(boot_betas)} bootstrap fits converged out of {n_bootstrap}; "
            f"standard errors were not returned.")
        return None

    return np.array(boot_betas).std(axis=0)   # [K, p]


# ══════════════════════════════════════════════════════════
# Internal implementation note
# ══════════════════════════════════════════════════════════

def hlme(
    data:        pd.DataFrame,
    fixed:       str,
    subject:     str,
    ng:          int   = 1,
    mixture:     str   = "~ time",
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
    n_bootstrap: int   = 0,
    verbose:     bool  = True,
    _X_override: "Optional[np.ndarray]" = None,   # Internal implementation note
) -> FastLCMMResult:
    """Fit a single-marker latent class mixed model."""

    # Internal implementation note
    dev = torch.device(
        device if (device == "cuda" and
                   torch.cuda.is_available()) else "cpu")

    if verbose:
        if dev.type == "cuda":
            name = torch.cuda.get_device_name(0)
            mem  = torch.cuda.get_device_properties(0
                   ).total_memory / 1e9
            print(f"\n── fastlcmm::hlme ── GPU: {name} ({mem:.1f}GB)")
        else:
            print("\n── fastlcmm::hlme ── Device: CPU")
        print(f"   ng={ng}, rep={rep}, maxiter={maxiter},"
              f" nwg={nwg}, bootstrap={n_bootstrap}")

    # Internal implementation note
    outcome_col, time_col = _outcome_and_time(fixed, data)
    mix_rhs   = mixture.split("~", 1)[-1].strip()
    degree    = _parse_degree(mix_rhs)
    rand_sl   = _parse_random_slope(random)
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
                    cor_time_col=cor_time_col)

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
        classmb_cols=cmb_cols, init_kwargs=init_kw)

    # Internal implementation note
    total_rep   = 1 if ng <= 1 else rep + (1 if B is not None else 0)
    best_ll     = -np.inf
    best_state  = None
    best_conv   = False
    best_niter  = maxiter
    best_any_ll = -np.inf
    best_any_state = None
    best_any_conv = False
    best_any_niter = maxiter
    rep_logliks = []

    if verbose:
        print(f"\n   Running {total_rep} reps ...")

    for r in range(total_rep):
        model = FastLCMM(**init_kw).to(dev)

        if r == rep and B is not None:
            _init_from_prev(model, B, tens)
            if verbose:
                print(f"  rep {r+1:3d}/{total_rep}"
                      f" | init from B (K={B.ng})")
        else:
            _init_random(model, seed=r * 137 + 13)

        ll, conv, nit = _fit_one(
            model, tens, maxiter, tol, verbose, r, total_rep)

        rep_logliks.append(ll if math.isfinite(ll) else -np.inf)

        if math.isfinite(ll):
            state = deepcopy(model.state_dict())
            if all(torch.isfinite(v).all().item()
                   for v in state.values()):
                if ll > best_any_ll:
                    best_any_ll = ll
                    best_any_state = state
                    best_any_conv = conv
                    best_any_niter = nit
                selectable = True
                if ng > 1:
                    with torch.no_grad():
                        pp_tmp = model.posterior_probs(
                            tens["X"], tens["Z"], tens["y"],
                            tens["time_obs"], tens["subject_idx"],
                            N, tens["W"], tens.get("cor_time_obs"))
                        selectable = bool(torch.mean(pp_tmp, dim=0).min().item() >= 0.01)
                if selectable and ll > best_ll:
                    best_ll    = ll
                    best_state = state
                    best_conv  = conv
                    best_niter = nit

    if best_state is None:
        if best_any_state is None:
            raise RuntimeError(
                f"All {total_rep} starting points failed for hlme; "
                f"try increasing rep, checking scaling, or simplifying the model.")
        best_ll = best_any_ll
        best_state = best_any_state
        best_conv = best_any_conv
        best_niter = best_any_niter

    # Internal implementation note
    bm = FastLCMM(**init_kw).to(dev)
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
                    bm._D2x2(k).cpu().numpy() * tens["y_std"]**2)
        ranef_var = np.stack(rv_list)                       # [K,q,q]

        pprob_t  = bm.posterior_probs(
            tens["X"], tens["Z"], tens["y"],
            tens["time_obs"], tens["subject_idx"],
            N, tens["W"], tens.get("cor_time_obs"))
        pprob_np = pprob_t.cpu().numpy()                    # [N, K]

    ym, ys, ts = tens["y_mean"], tens["y_std"], tens["time_scale"]
    beta_orig = _destandardize(beta_raw, ym, ys, ts, degree)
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
    bic     = -2 * best_ll + npm * math.log(N)
    aic     = -2 * best_ll + 2 * npm

    assigned = pprob_np.argmax(axis=1)
    avg_pp   = float(pprob_np.max(axis=1).mean())

    # Internal implementation note
    pprob_df = pd.DataFrame(
        pprob_np,
        columns=[f"prob_class{k+1}" for k in range(ng)])
    pprob_df.insert(0, "subject_id", tens["subjects"])
    pprob_df.insert(1, "class", assigned + 1)

    if verbose:
        print(f"\n── Best ──  loglik={best_ll:.4f}"
              f"  BIC={bic:.4f}"
              f"  {'✓' if best_conv else '△'} ({best_niter} iters)")
        for k in range(ng):
            n_k = int((assigned==k).sum())
            print(f"   Class {k+1}: π={pi_global[k]:.3f}  n={n_k}")

    # ── Bootstrap SE ──────────────────────────────────────
    fixef_se = None
    if n_bootstrap > 0:
        if verbose:
            print(f"\n   Bootstrap SE (B={n_bootstrap}) ...")
        fixef_se = _bootstrap_se(
            data, subject, time_col, outcome_col,
            best_state, tens, model_cfg,
            n_bootstrap, 50, tol, dev, verbose)

    # Internal implementation note
    result = FastLCMMResult(
        ng=ng, loglik=best_ll, BIC=bic, AIC=aic,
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

    if verbose:
        result.summary()

    return result


# ══════════════════════════════════════════════════════════
# Spline basis handling
# ══════════════════════════════════════════════════════════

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
                    mixture or "~ time", random, classmb,
                    nwg=nwg, idiag=idiag, cor=cor, rep=rep, maxiter=maxiter,
                    tol=tol, B=B, device=device,
                    n_bootstrap=n_bootstrap, verbose=verbose)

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
              f"(df={spline_spec['df']}) → "
              f"{X_spline.shape[1]} columns")

    # Formula parsing
    # Internal implementation note
    fixed_placeholder   = f"{outcome} ~ {time_col}"
    mixture_placeholder = f"~ {time_col}" if mixture else "~ time"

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
        _X_override   = X_spline,         # Internal implementation note
    )

    # Internal implementation note
    result.fixed_formula   = fixed
    result.mixture_formula = mixture
    result._spline_basis   = sb
    result._time_col       = time_col

    return result
