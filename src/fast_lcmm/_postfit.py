"""Post-fit summaries, prediction helpers, plotting, and diagnostics."""

from __future__ import annotations
from typing import Optional, List
import numpy as np
import pandas as pd

from ._result import FastLCMMResult


# ═══════════════════════════════════════════════════════════
# summarytable()
# ═══════════════════════════════════════════════════════════

def summarytable(*models: FastLCMMResult) -> pd.DataFrame:
    """Return a compact comparison table for fitted models."""
    rows = []
    for m in models:
        # Internal implementation note
        if m.ng > 1 and m.pprob is not None:
            pp = m.pprob[[c for c in m.pprob.columns
                           if c.startswith("prob_")]].values
            eps = 1e-10
            entropy = 1.0 - (
                np.sum(-pp * np.log(pp + eps)) /
                (m.n_subjects * np.log(m.ng))
            )
        else:
            entropy = 1.0

        sizes = np.bincount(m.assigned_class, minlength=m.ng)
        pcts  = "  ".join(
            f"{100*n/m.n_subjects:.1f}%" for n in sizes)

        rows.append({
            "g":           m.ng,
            "loglik":      round(m.loglik, 2),
            "conv":        m.conv,
            "npm":         m.npm,
            "AIC":         round(m.AIC, 2),
            "BIC":         round(m.BIC, 2),
            "entropy":     round(entropy, 4),
            "avg.postprob":round(m.avg_postprob, 4),
            "%class":      pcts,
        })

    df = pd.DataFrame(rows)
    best = df["BIC"].idxmin()
    df["BIC_best"] = ""
    df.loc[best, "BIC_best"] = "← best"
    return df


# ═══════════════════════════════════════════════════════════
# postprob()
# ═══════════════════════════════════════════════════════════

def postprob(model: FastLCMMResult) -> pd.DataFrame:
    """Return posterior class probabilities for a fitted model."""
    if model.pprob is not None:
        return model.pprob.copy()

    # Internal implementation note
    df = pd.DataFrame({"subject_id": model.subject_ids})
    df["class"] = model.assigned_class + 1
    for k in range(model.ng):
        df[f"prob_class{k+1}"] = np.nan
    return df


# ═══════════════════════════════════════════════════════════
# plot_trajectories()
# ═══════════════════════════════════════════════════════════

def plot_trajectories(model:       FastLCMMResult,
                      data:        pd.DataFrame,
                      subject_col: str,
                      time_col:    str,
                      outcome_col: str,
                      max_indiv:   int = 50,
                      figsize:     tuple = (12, 5),
                      title:       Optional[str] = None):
    """Plot average fitted trajectories and optional individual curves."""
    try:
        import matplotlib.pyplot as plt
        import matplotlib.cm as cm
    except ImportError:
        print("matplotlib is required for plotting; install it with `pip install matplotlib`.")
        return None

    K      = model.ng
    colors = cm.Set1(np.linspace(0, 0.85, K))

    t_min  = data[time_col].min()
    t_max  = data[time_col].max()
    ts_    = model._time_scale or t_max
    t_fine = np.linspace(t_min, t_max, 300)
    t_sc   = t_fine / ts_

    def _predict(k, t_sc_arr):
        """Predict one class trajectory on the requested time grid."""
        b = model.fixef[k]
        y = b[0]
        for d in range(1, len(b)):
            y = y + b[d] * t_sc_arr ** d
        return y

    fig, axes = plt.subplots(1, 2, figsize=figsize)

    # Internal implementation note
    for k in range(K):
        n_k = int((model.assigned_class == k).sum())
        label = (f"Class {k+1}  "
                 f"n={n_k} ({100*model.proportions[k]:.0f}%)")
        axes[0].plot(t_fine, _predict(k, t_sc),
                     color=colors[k], linewidth=2.5, label=label)

    axes[0].set_xlabel(time_col)
    axes[0].set_ylabel(outcome_col)
    axes[0].set_title("Predicted mean trajectories")
    axes[0].legend(fontsize=9)
    axes[0].grid(True, alpha=0.3)

    # Internal implementation note
    pp = postprob(model)
    merged = data.merge(
        pp[["subject_id", "class"]].rename(
            columns={"subject_id": subject_col}),
        on=subject_col, how="left")

    for k in range(K):
        subjs_k = merged.loc[
            merged["class"] == k + 1, subject_col
        ].unique()[:max_indiv]
        for s in subjs_k:
            sd = (merged[merged[subject_col] == s]
                  .sort_values(time_col))
            axes[1].plot(sd[time_col], sd[outcome_col],
                        color=colors[k], alpha=0.12,
                        linewidth=0.8)
        axes[1].plot(t_fine, _predict(k, t_sc),
                     color=colors[k], linewidth=2.5,
                     label=f"Class {k+1}")

    axes[1].set_xlabel(time_col)
    axes[1].set_ylabel(outcome_col)
    axes[1].set_title("Individual trajectories by class")
    axes[1].legend(fontsize=9)
    axes[1].grid(True, alpha=0.3)

    if title is None:
        title = (f"fastlcmm — ng={K}, "
                 f"BIC={model.BIC:.1f}, "
                 f"avg.pp={model.avg_postprob:.3f}")
    fig.suptitle(title, fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.show()
    return fig


# ═══════════════════════════════════════════════════════════
# plot_rep_logliks()
# ═══════════════════════════════════════════════════════════

def plot_rep_logliks(model: FastLCMMResult,
                     figsize: tuple = (8, 4)):
    """Plot average fitted trajectories and optional individual curves."""
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib is required for plotting; install it with `pip install matplotlib`.")
        return None

    lls = [ll for ll in model.rep_logliks
           if not np.isinf(ll) and not np.isnan(ll)]
    if not lls:
        print("matplotlib is required for plotting; install it with `pip install matplotlib`.")
        return None

    best_ll = max(lls)
    fig, ax = plt.subplots(figsize=figsize)
    ax.scatter(range(1, len(lls) + 1), lls,
               alpha=0.7, s=40, color="steelblue",
               label="rep loglik")
    ax.axhline(best_ll, color="red",
               linestyle="--", linewidth=1.5,
               label=f"best = {best_ll:.2f}")
    ax.set_xlabel("Rep index")
    ax.set_ylabel("log-likelihood")
    ax.set_title(f"Grid search (ng={model.ng},"
                 f" {len(lls)} reps)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()
    return fig


# ═══════════════════════════════════════════════════════════
# adjusted_rand_index()
# ═══════════════════════════════════════════════════════════

def adjusted_rand_index(labels_true: np.ndarray,
                        labels_pred: np.ndarray) -> float:
    """Compute adjusted Rand index with a small manual fallback."""
    try:
        from sklearn.metrics import adjusted_rand_score
        return float(adjusted_rand_score(labels_true, labels_pred))
    except ImportError:
        # Internal implementation note
        return _ari_manual(labels_true, labels_pred)


def _ari_manual(a: np.ndarray, b: np.ndarray) -> float:
    """Manual adjusted Rand index implementation used when sklearn is absent."""
    from itertools import combinations
    n = len(a)
    # Internal implementation note
    classes_a = np.unique(a)
    classes_b = np.unique(b)
    contingency = np.array([[np.sum((a == ca) & (b == cb))
                              for cb in classes_b]
                             for ca in classes_a])
    sum_comb = lambda n: n * (n - 1) / 2
    # Internal implementation note
    n_pairs = sum_comb(n)
    a_pairs = sum(sum_comb(contingency.sum(axis=1)))
    b_pairs = sum(sum_comb(contingency.sum(axis=0)))
    ab_pairs= sum(sum_comb(contingency[i, j])
                  for i in range(len(classes_a))
                  for j in range(len(classes_b)))
    expected = a_pairs * b_pairs / n_pairs
    max_val  = (a_pairs + b_pairs) / 2
    if max_val - expected < 1e-10:
        return 1.0
    return (ab_pairs - expected) / (max_val - expected)


# ══════════════════════════════════════════════════════════
# Internal implementation note
# ══════════════════════════════════════════════════════════

def hessian_se(model_result: FastLCMMResult,
               data: "pd.DataFrame",
               subject: str,
               verbose: bool = True) -> Optional[np.ndarray]:
    """Compute Hessian-based standard errors when the Hessian is well conditioned."""
    import torch
    from ._fit import _prepare, _parse_degree, _parse_random_slope,\
        _parse_classmb_cols, _outcome_and_time
    from ._core import FastLCMM

    dev = torch.device("cpu")   # Internal implementation note

    fixed   = model_result.fixed_formula
    random  = model_result.random_formula
    classmb = model_result.classmb_formula

    outcome_col, time_col = _outcome_and_time(fixed, data)
    degree   = model_result._degree
    rand_sl  = _parse_random_slope(random)
    cmb_cols = _parse_classmb_cols(classmb, data)

    tens = _prepare(data, subject, time_col, outcome_col,
                    degree, rand_sl, cmb_cols, dev,
                    y_mean=model_result._y_mean,
                    y_std=model_result._y_std,
                    time_scale=model_result._time_scale)

    ng = model_result.ng
    p  = tens["n_fixed"]
    q  = tens["n_random"]
    mb = tens["n_classmb"]

    model = FastLCMM(K=ng, p=p, q=q,
                     nwg=model_result.conv != -1,
                     n_classmb=mb).to(dev)

    # Internal implementation note
    # Internal implementation note
    with torch.no_grad():
        ym, ys, ts = (model_result._y_mean,
                      model_result._y_std,
                      model_result._time_scale)
        for k in range(ng):
            b = model_result.fixef[k]
            model.beta.data[k, 0] = float((b[0] - ym) / ys)
            for d in range(1, min(p, len(b))):
                model.beta.data[k, d] = float(b[d] * (ts**d) / ys)

    # Internal implementation note
    params = list(model.parameters())
    flat_params = torch.cat([p_.detach().flatten()
                              for p_ in params])
    flat_params.requires_grad_(True)

    if verbose:
        print("  Computing Hessian SE ...")

    def loglik_flat(fp):
        # Internal implementation note
        offset = 0
        for p_ in params:
            n = p_.numel()
            p_.data.copy_(fp[offset:offset+n].reshape(p_.shape))
            offset += n
        return model.compute_loglik(
            tens["X"], tens["Z"], tens["y"],
            tens["time_obs"], tens["subject_idx"],
            tens["N"], tens["W"])

    try:
        from torch.autograd.functional import hessian
        H = hessian(loglik_flat, flat_params)           # [n_params, n_params]
        H_np = H.detach().numpy()

        # Internal implementation note
        neg_H = -H_np
        # Internal implementation note
        neg_H += np.eye(len(neg_H)) * 1e-6

        # SE = sqrt(diag(H⁻¹))
        inv_H = np.linalg.inv(neg_H)
        diag  = np.diag(inv_H)
        if np.any(diag < 0):
            if verbose:
                print("matplotlib is required for plotting; install it with `pip install matplotlib`.")
            return None

        se_flat = np.sqrt(np.maximum(diag, 0))

        # Internal implementation note
        if hasattr(model, "pi_logits"):
            n_pi = ng
        else:
            n_pi = (ng-1) * mb
        # Internal implementation note
        beta_se_scaled = se_flat[n_pi:n_pi + ng * p].reshape(ng, p)

        # Internal implementation note
        beta_se = beta_se_scaled.copy()
        beta_se[:, 0] *= ys            # Internal implementation note
        for d in range(1, p):
            beta_se[:, d] *= ys / (ts**d)

        if verbose:
            print("  ✓ Hessian SE computed")
        return beta_se

    except Exception as e:
        if verbose:
            print(f"  ✗ Hessian SE failed: {e}")
        return None


def ci_beta(model_result: FastLCMMResult,
            data: "pd.DataFrame",
            subject: str,
            alpha: float = 0.05,
            se_source: str = "auto") -> "pd.DataFrame":
    """Return fixed-effect estimates with confidence intervals."""
    from scipy import stats
    z = stats.norm.ppf(1 - alpha / 2)

    se = None
    # Bootstrap standard-error calculation
    if se_source in ("auto", "bootstrap"):
        se = model_result.fixef_se

    # Bootstrap standard-error calculation
    if se is None and se_source in ("auto", "hessian"):
        se = hessian_se(model_result, data, subject)

    if se is None:
        raise ValueError(
            "No standard errors are available. Fit with bootstrap or provide se_source explicitly.")

    # Internal implementation note
    import warnings as _w
    if se_source != "bootstrap" and model_result.fixef_se is None:
        se_cv = se / (np.abs(model_result.fixef) + 1e-6)
        if np.any(se_cv > 100):
            _w.warn(
                "Some standard errors are extremely large relative to their estimates; "
                "interpret Wald intervals cautiously.",
                UserWarning, stacklevel=2)

    rows = []
    n_p = model_result.fixef.shape[1]
    col_names = (["intercept"] +
                 [f"time^{d}" if d > 1 else "time"
                  for d in range(1, n_p)])

    for k in range(model_result.ng):
        for j, name in enumerate(col_names):
            est = model_result.fixef[k, j]
            s   = se[k, j]
            rows.append({
                "class":    k + 1,
                "param":    name,
                "estimate": round(float(est), 4),
                "se":       round(float(s),   4),
                "lower":    round(float(est - z * s), 4),
                "upper":    round(float(est + z * s), 4),
            })

    return pd.DataFrame(rows)


def wald_test(model_result: FastLCMMResult,
              contrast: np.ndarray,
              se: Optional[np.ndarray] = None) -> dict:
    """Return fixed-effect estimates with confidence intervals."""
    from scipy import stats

    se_mat = se if se is not None else model_result.fixef_se
    if se_mat is None:
        raise ValueError("Standard errors are required for Wald tests.")

    # Internal implementation note
    L   = np.asarray(contrast)
    b   = model_result.fixef.flatten()
    Lb  = (L * model_result.fixef).sum()

    # Internal implementation note
    se_lb = np.sqrt((L**2 * se_mat**2).sum())

    stat    = (Lb / (se_lb + 1e-12)) ** 2
    p_value = float(1 - stats.chi2.cdf(stat, df=1))

    return {"stat": round(stat, 4), "df": 1, "p_value": round(p_value, 4)}


# ══════════════════════════════════════════════════════════
# Internal implementation note
# ══════════════════════════════════════════════════════════

def predict_y(model_result:  FastLCMMResult,
              newdata:       "pd.DataFrame",
              subject_col:   str,
              time_col:      str,
              var_method:    str = "none") -> "pd.DataFrame":
    """Estimate explained variation for covariates or time effects."""
    fixef   = model_result.fixef        # [K, p]
    pprob   = model_result.pprob        # DataFrame
    K       = model_result.ng
    degree  = model_result._degree
    ts      = model_result._time_scale

    # Internal implementation note
    has_spline = hasattr(model_result, "_spline_basis")

    rows = []
    for _, row in newdata.iterrows():
        sid = row[subject_col]
        t   = float(row[time_col])
        t_s = t / ts

        if has_spline:
            sp_row = model_result._spline_basis.transform(
                np.array([t]))[0]
            x_vec  = sp_row
        else:
            x_vec = np.array([1.0] + [t_s**d for d in range(1, degree+1)])

        # Internal implementation note
        preds_k = {}
        for k in range(K):
            b       = fixef[k]            # Internal implementation note
            if has_spline:
                # Internal implementation note
                # Internal implementation note
                # Internal implementation note
                pred = float(b @ x_vec[:len(b)])
            else:
                pred = float(b[0] + sum(
                    b[d] * (t/ts)**d for d in range(1, degree+1)))
            preds_k[f"pred_class{k+1}"] = round(pred, 4)

        # Internal implementation note
        subj_pp = pprob[pprob["subject_id"] == sid]
        if len(subj_pp) > 0:
            cls_assigned = int(subj_pp["class"].iloc[0])
            pp_vals = np.array([
                float(subj_pp[f"prob_class{k+1}"].iloc[0])
                for k in range(K)])
            pred_avg = sum(
                pp_vals[k] * preds_k[f"pred_class{k+1}"]
                for k in range(K))
        else:
            cls_assigned = -1
            pred_avg = np.nan

        row_dict = {
            "subject_id": sid,
            "time":       t,
            "class":      cls_assigned,
        }
        row_dict.update(preds_k)
        row_dict["pred"] = round(pred_avg, 4) if not np.isnan(pred_avg) else np.nan
        rows.append(row_dict)

    return pd.DataFrame(rows)


# ══════════════════════════════════════════════════════════
# Internal implementation note
# ══════════════════════════════════════════════════════════

def _fill_gaussian_model_from_result(model, model_result: FastLCMMResult, p: int):
    """Load Gaussian hlme parameters stored in FastLCMMResult into a model."""
    import torch

    ym = float(model_result._y_mean)
    ys = float(model_result._y_std)
    ts = float(model_result._time_scale)
    ng = int(model_result.ng)

    with torch.no_grad():
        props = np.asarray(model_result.proportions, dtype=float)
        if props.size == ng and hasattr(model, "pi_logits"):
            props = np.clip(props, 1e-8, 1.0)
            model.pi_logits.data.copy_(
                torch.tensor(np.log(props), dtype=model.pi_logits.dtype)
            )

        for k in range(ng):
            b = np.asarray(model_result.fixef[k], dtype=float)
            model.beta.data[k, 0] = float((b[0] - ym) / ys)
            for d in range(1, min(p, len(b))):
                model.beta.data[k, d] = float(b[d] * (ts ** d) / ys)

        sigma = np.asarray(model_result.stderr, dtype=float)
        if sigma.size:
            model.log_sigma.data[0] = float(np.log(max(float(sigma[0]) / ys, 1e-8)))

        rv = np.asarray(model_result.ranef_var, dtype=float)
        if rv.ndim == 3 and rv.shape[0] >= 1:
            D = rv[0] / (ys ** 2)
            if model.q == 1:
                model.chol_D.data[0, 0] = float(np.log(max(np.sqrt(D[0, 0]), 1e-8)))
            elif model.q == 2:
                D = D + np.eye(2) * 1e-8
                try:
                    L = np.linalg.cholesky(D)
                except np.linalg.LinAlgError:
                    L = np.linalg.cholesky(D + np.eye(2) * 1e-5)
                if model.idiag:
                    model.chol_D.data[0, 0] = float(np.log(max(L[0, 0], 1e-8)))
                    model.chol_D.data[0, 1] = float(np.log(max(L[1, 1], 1e-8)))
                else:
                    model.chol_D.data[0, 0] = float(np.log(max(L[0, 0], 1e-8)))
                    model.chol_D.data[0, 1] = float(L[1, 0])
                    model.chol_D.data[0, 2] = float(np.log(max(L[1, 1], 1e-8)))


def _epoce_loglik(model_result: FastLCMMResult,
                  data: pd.DataFrame,
                  subject_col: str,
                  time_col: str,
                  outcome_col: str,
                  device: str = "cpu") -> tuple[float, int, int]:
    """Compute marginal Gaussian log-likelihood for new data."""
    import torch
    from ._fit import _prepare, _parse_random_slope, _parse_classmb_cols
    from ._core import FastLCMM

    random = model_result.random_formula or "~ 1"
    classmb = model_result.classmb_formula or ""
    rand_sl = _parse_random_slope(random)
    cmb_cols = _parse_classmb_cols(classmb, data)
    degree = int(model_result._degree)
    dev = torch.device(device)

    tens = _prepare(
        data, subject_col, time_col, outcome_col,
        degree, rand_sl, cmb_cols, dev,
        y_mean=model_result._y_mean,
        y_std=model_result._y_std,
        time_scale=model_result._time_scale,
    )
    p = int(tens["n_fixed"])
    q = int(tens["n_random"])

    # For classmb models we use the fitted marginal class proportions for
    # prediction unless the fitted class-membership coefficients are stored.
    model = FastLCMM(K=model_result.ng, p=p, q=q, nwg=False, n_classmb=0).to(dev)
    _fill_gaussian_model_from_result(model, model_result, p)
    model.eval()
    with torch.no_grad():
        ll = model.compute_loglik(
            tens["X"], tens["Z"], tens["y"],
            tens["time_obs"], tens["subject_idx"],
            tens["N"], None,
        )
    return float(ll), int(tens["N"]), int(tens["N_obs"])


def epoce(model_result: FastLCMMResult,
          data_train: "pd.DataFrame",
          data_test: "pd.DataFrame",
          subject_col: str,
          time_col: str,
          outcome_col: str,
          cv: int = 0,
          device: str = "cpu",
          seed: int = 42,
          refit_rep: int = 3,
          refit_maxiter: int = 80) -> dict:
    """Expected prognostic observed cross-entropy style score.

    Lower is better. This implementation computes the out-of-sample marginal
    Gaussian log-likelihood per subject using the fitted fast_lcmm parameters.
    If cv > 1, it additionally refits the same model family across subject-level
    folds and reports mean/sd cross-validated EPOCE.

    Notes:
    - This is the stable fast_lcmm P5 API for single-outcome Gaussian hlme.
    - Nonlinear lcmm links and exact R conditional EPOCE are kept as parity
      validation targets, not silently mixed into this Gaussian score.
    """
    from ._fit import hlme

    ll_test, n_subjects, n_obs = _epoce_loglik(
        model_result, data_test, subject_col, time_col, outcome_col, device=device
    )
    out = {
        "epoce": float(-ll_test / max(n_subjects, 1)),
        "loglik_test": float(ll_test),
        "n_subjects": int(n_subjects),
        "n_obs": int(n_obs),
        "scale": "per_subject",
        "method": "marginal_gaussian_loglik",
    }

    if cv and cv > 1:
        rng = np.random.default_rng(seed)
        subjects = np.asarray(pd.unique(data_train[subject_col]))
        rng.shuffle(subjects)
        folds = np.array_split(subjects, cv)
        vals = []
        for i in range(cv):
            test_ids = set(folds[i])
            train_df = data_train[~data_train[subject_col].isin(test_ids)]
            test_df = data_train[data_train[subject_col].isin(test_ids)]
            if train_df.empty or test_df.empty:
                continue
            try:
                m_cv = hlme(
                    train_df,
                    model_result.fixed_formula,
                    subject=subject_col,
                    ng=model_result.ng,
                    mixture=model_result.mixture_formula or "~ time",
                    random=model_result.random_formula or "~ 1",
                    classmb=model_result.classmb_formula or "",
                    rep=refit_rep,
                    maxiter=refit_maxiter,
                    device=device,
                    verbose=False,
                )
                ll_cv, n_cv, _ = _epoce_loglik(
                    m_cv, test_df, subject_col, time_col, outcome_col, device=device
                )
                vals.append(float(-ll_cv / max(n_cv, 1)))
            except Exception:
                continue
        if vals:
            out["epoce_cv"] = float(np.mean(vals))
            out["epoce_cv_sd"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
            out["cv_folds_used"] = int(len(vals))

    for k, v in list(out.items()):
        if isinstance(v, float):
            out[k] = round(v, 6)
    return out

def WaldMult(model_result: FastLCMMResult,
             contrast: np.ndarray,
             se: Optional[np.ndarray] = None) -> dict:
    """R-name alias for wald_test.

    This function currently uses the same diagonal-SE approximation as
    wald_test. Full R parity requires the full variance-covariance matrix.
    """
    return wald_test(model_result, contrast=contrast, se=se)


def externVar(model_result: FastLCMMResult,
              data: pd.DataFrame,
              subject_col: str,
              variables: list[str] | str) -> pd.DataFrame:
    """Summarize external variables by assigned latent class.

    Numeric variables are reported as n/mean/sd/median. Non-numeric variables
    are reported as class-wise counts and percentages. This is intentionally a
    table-oriented Python API; R exact test statistics are validation targets.
    """
    if isinstance(variables, str):
        variables = [variables]
    pp = postprob(model_result)[["subject_id", "class"]].rename(
        columns={"subject_id": subject_col}
    )
    subj = data[[subject_col] + variables].drop_duplicates(subject_col)
    merged = pp.merge(subj, on=subject_col, how="left")
    rows = []
    for var in variables:
        if pd.api.types.is_numeric_dtype(merged[var]):
            grouped = merged.groupby("class", dropna=False)[var]
            for cls, values in grouped:
                v = values.dropna()
                rows.append({
                    "variable": var,
                    "class": int(cls) if pd.notna(cls) else None,
                    "level": "",
                    "n": int(v.shape[0]),
                    "mean": float(v.mean()) if len(v) else np.nan,
                    "sd": float(v.std(ddof=1)) if len(v) > 1 else np.nan,
                    "median": float(v.median()) if len(v) else np.nan,
                    "count": np.nan,
                    "percent": np.nan,
                })
        else:
            counts = (
                merged.groupby(["class", var], dropna=False)
                .size()
                .reset_index(name="count")
            )
            totals = merged.groupby("class", dropna=False).size().rename("total")
            counts = counts.merge(totals, on="class", how="left")
            for _, row in counts.iterrows():
                rows.append({
                    "variable": var,
                    "class": int(row["class"]) if pd.notna(row["class"]) else None,
                    "level": str(row[var]),
                    "n": int(row["total"]),
                    "mean": np.nan,
                    "sd": np.nan,
                    "median": np.nan,
                    "count": int(row["count"]),
                    "percent": float(row["count"] / row["total"]) if row["total"] else np.nan,
                })
    return pd.DataFrame(rows)


def VarExpl(model_result: FastLCMMResult,
            data: pd.DataFrame,
            subject_col: str,
            time_col: str,
            outcome_col: str) -> pd.DataFrame:
    """Approximate variance explained by class-specific mean trajectories.

    The returned table is useful for reviewer-facing diagnostics. Exact R
    VarExpl parity remains a validation item because R uses model-specific
    decomposition details.
    """
    pred = predict_y(model_result, data, subject_col, time_col)
    work = data[[subject_col, time_col, outcome_col]].merge(
        pred[[subject_col if subject_col in pred.columns else "subject_id",
              "time", "pred"]],
        left_on=[subject_col, time_col],
        right_on=[subject_col if subject_col in pred.columns else "subject_id", "time"],
        how="left",
    )
    y = work[outcome_col].astype(float).to_numpy()
    yhat = work["pred"].astype(float).to_numpy()
    mask = np.isfinite(y) & np.isfinite(yhat)
    total = float(np.var(y[mask], ddof=1)) if mask.sum() > 1 else np.nan
    resid = float(np.var(y[mask] - yhat[mask], ddof=1)) if mask.sum() > 1 else np.nan
    explained = np.nan if not np.isfinite(total) or total <= 0 else 1.0 - resid / total
    return pd.DataFrame([{
        "outcome": outcome_col,
        "n_obs": int(mask.sum()),
        "total_variance": total,
        "residual_variance": resid,
        "var_explained": explained,
    }])


def Diffepoce(epoce_a: dict,
              epoce_b: dict,
              label_a: str = "model_a",
              label_b: str = "model_b") -> pd.DataFrame:
    """Compare two EPOCE outputs.

    The primary contrast is model_b - model_a. Negative values favor model_b
    because lower EPOCE is better.
    """
    a = float(epoce_a["epoce"])
    b = float(epoce_b["epoce"])
    diff = b - a
    rel = diff / max(abs(a), 1e-12)
    rows = [{
        "model_a": label_a,
        "model_b": label_b,
        "epoce_a": a,
        "epoce_b": b,
        "diff_b_minus_a": diff,
        "relative_diff_pct": rel * 100.0,
        "preferred": label_b if b < a else label_a,
        "scale": epoce_a.get("scale", epoce_b.get("scale", "per_subject")),
        "method": epoce_a.get("method", epoce_b.get("method", "")),
    }]
    if "epoce_cv" in epoce_a and "epoce_cv" in epoce_b:
        cv_a = float(epoce_a["epoce_cv"])
        cv_b = float(epoce_b["epoce_cv"])
        rows[0]["epoce_cv_a"] = cv_a
        rows[0]["epoce_cv_b"] = cv_b
        rows[0]["diff_cv_b_minus_a"] = cv_b - cv_a
    return pd.DataFrame(rows)

