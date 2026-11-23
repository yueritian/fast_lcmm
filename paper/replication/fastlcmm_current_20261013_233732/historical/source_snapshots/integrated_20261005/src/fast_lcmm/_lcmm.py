"""Single-marker LCMM fitting routines with link functions."""

from __future__ import annotations
import re, math, warnings
from copy import deepcopy
from typing import Optional, List

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from ._core   import FastLCMM, _scatter_sum, LOG2PI
from ._result import FastLCMMResult
from ._link   import LinkFunction, make_link
from ._fit    import (_prepare,
                      _parse_classmb_cols, _destandardize,
                      _init_random, _init_from_prev,
                      _bootstrap_se, _fit_one, _covariance_original,
                      _resolve_single_dtype)
from ._spec import validate_formula, validate_fit_controls


# ══════════════════════════════════════════════════════════
# Internal implementation note
# ══════════════════════════════════════════════════════════

class FastLCMMLink(FastLCMM):
    """FastLCMM module that applies a link function before Gaussian modeling."""

    def __init__(self, K, p, q=1, nwg=True, idiag=False, n_classmb=0,
                 link: str = "linear", **link_kwargs):
        super().__init__(K=K, p=p, q=q, nwg=nwg, idiag=idiag, n_classmb=n_classmb)
        self.link_fn   = make_link(link, **link_kwargs)
        self.link_name = link
        self.configure_constraints()

    def configure_constraints(self):
        """Fix the latent measurement-error scale; estimate default class priors."""
        with torch.no_grad():
            self.log_sigma.zero_()
        self.log_sigma.requires_grad_(False)
        if hasattr(self, "pi_logits"):
            self.pi_logits.requires_grad_(self.K > 1)

    def _latent_beta(self):
        beta = self.beta.clone()
        beta[0, 0] = 0.0
        return beta

    def canonicalize_location(self):
        """Move an initialization's first intercept into its marker link."""
        with torch.no_grad():
            shift = self.beta[0, 0].clone()
            self.beta[:, 0].sub_(shift)
            if self.link_name == "linear":
                self.link_fn.intercept.add_(shift * self.link_fn._scale())
            elif self.link_name == "beta":
                self.link_fn.beta3.add_(shift * torch.exp(self.link_fn.log_beta4))
            elif self.link_name == "splines":
                self.link_fn.raw_coef[0].sub_(shift)
            elif self.link_name == "thresholds":
                self.link_fn.first_threshold.sub_(shift)
        self.configure_constraints()

    def _ll_rand_intercept_link(self,
                                 resid:       torch.Tensor,
                                 subject_idx: torch.Tensor,
                                 log_jac:     torch.Tensor,
                                 N: int, k: int,
                                 sum_lj:      torch.Tensor | None = None) -> torch.Tensor:
        """Subject likelihood for a random-intercept linked outcome model."""
        sigma2 = self._sigma2(k)
        d2     = self._d2(k)

        n_i    = _scatter_sum(torch.ones_like(resid), subject_idx, N)
        sum_r  = _scatter_sum(resid,       subject_idx, N)
        sum_r2 = _scatter_sum(resid**2,    subject_idx, N)
        if sum_lj is None:
            sum_lj = _scatter_sum(log_jac, subject_idx, N)

        denom   = sigma2 + n_i * d2
        quad    = sum_r2/sigma2 - d2*sum_r**2/(sigma2*denom)
        log_det = (n_i-1)*torch.log(sigma2) + torch.log(denom)

        ll_gauss = -0.5*(n_i*LOG2PI + log_det + quad)
        return ll_gauss + sum_lj                              # [N]

    def _ll_thresholds_rand_intercept(self,
                                      y: torch.Tensor,
                                      eta: torch.Tensor,
                                      subject_idx: torch.Tensor,
                                      N: int, k: int,
                                      n_quad: int = 30) -> torch.Tensor:
        """Ordinal threshold likelihood integrated over a random intercept.

        The Gauss-Hermite nodes are evaluated as one [Q, n_obs] batch and
        aggregated to [Q, n_subjects] with a single scatter_add. This avoids
        the Python loop over quadrature nodes that dominated thresholds runs.
        """
        nodes_np, weights_np = np.polynomial.hermite.hermgauss(n_quad)
        nodes = torch.tensor(nodes_np, dtype=eta.dtype, device=eta.device)
        weights = torch.tensor(weights_np, dtype=eta.dtype, device=eta.device)
        log_weights = torch.log(weights.clamp_min(1e-30)) - 0.5 * math.log(math.pi)

        sd_b = torch.sqrt(self._d2(k).clamp_min(1e-10))
        eta_nodes = eta.unsqueeze(0) + math.sqrt(2.0) * sd_b * nodes.unsqueeze(1)
        ll_obs = self.link_fn.log_prob_ordinal(y.unsqueeze(0), eta_nodes)

        idx = subject_idx.unsqueeze(0).expand(n_quad, -1)
        ll_subject = torch.zeros(
            n_quad, N, dtype=ll_obs.dtype, device=ll_obs.device
        ).scatter_add(1, idx, ll_obs)
        return torch.logsumexp(ll_subject + log_weights.unsqueeze(1), dim=0)

    def compute_loglik(self, X, Z, y, time_obs,
                       subject_idx, N, W=None, cor_time_obs=None):
        """Compute linked-outcome marginal log-likelihood."""
        dev = y.device
        pi  = self._pi(N, W, dev)

        # Link-function Jacobian contribution
        gy      = self.link_fn(y)
        log_jac = self.link_fn.log_jacobian(y)
        sum_lj = None
        if self.link_name != "thresholds":
            sum_lj = _scatter_sum(log_jac, subject_idx, N)

        ll_list = []
        for k in range(self.K):
            resid = gy - X @ self._latent_beta()[k]

            if self.link_name == "thresholds":
                # Internal implementation note
                eta    = X @ self._latent_beta()[k]
                if self.q == 1:
                    ll_k = self._ll_thresholds_rand_intercept(
                        y, eta, subject_idx, N, k)
                else:
                    raise ValueError("thresholds currently supports only a random intercept")
            elif self.q == 1:
                ll_k = self._ll_rand_intercept_link(
                    resid, subject_idx, log_jac, N, k, sum_lj=sum_lj)
            else:
                # Random-effect covariance handling
                ll_k  = self._ll_rand_slope(
                    resid, time_obs, subject_idx, N, k)
                ll_k  = ll_k + sum_lj

            ll_list.append(ll_k)

        log_lik_mat = torch.stack(ll_list, dim=1)
        log_pi = (torch.log(pi.clamp(1e-10)).unsqueeze(0)
                  if pi.dim() == 1
                  else torch.log(pi.clamp(1e-10)))
        log_joint = log_lik_mat + log_pi
        return torch.logsumexp(log_joint, dim=1).sum()

    @torch.no_grad()
    def posterior_probs(self, X, Z, y, time_obs, subject_idx, N, W=None, cor_time_obs=None):
        """Posterior class probabilities using the same link likelihood as fitting."""
        dev = y.device
        pi = self._pi(N, W, dev)

        gy = self.link_fn(y)
        log_jac = self.link_fn.log_jacobian(y)
        sum_lj = None
        if self.link_name != "thresholds":
            sum_lj = _scatter_sum(log_jac, subject_idx, N)

        ll_list = []
        for k in range(self.K):
            resid = gy - X @ self._latent_beta()[k]

            if self.link_name == "thresholds":
                eta = X @ self._latent_beta()[k]
                if self.q == 1:
                    ll_k = self._ll_thresholds_rand_intercept(
                        y, eta, subject_idx, N, k)
                else:
                    raise ValueError("thresholds currently supports only a random intercept")
            elif self.q == 1:
                ll_k = self._ll_rand_intercept_link(
                    resid, subject_idx, log_jac, N, k, sum_lj=sum_lj)
            else:
                ll_k = self._ll_rand_slope(
                    resid, time_obs, subject_idx, N, k)
                ll_k = ll_k + sum_lj

            ll_list.append(ll_k)

        log_lik_mat = torch.stack(ll_list, dim=1)
        if pi.dim() == 1:
            log_pi = torch.log(pi.clamp(1e-10)).unsqueeze(0)
        else:
            log_pi = torch.log(pi.clamp(1e-10))

        log_joint = log_lik_mat + log_pi
        log_post = log_joint - torch.logsumexp(log_joint, dim=1, keepdim=True)
        return torch.exp(log_post)

    def forward(self, X, Z, y, time_obs, subject_idx, N, W=None, cor_time_obs=None):
        return -self.compute_loglik(X, Z, y, time_obs,
                                     subject_idx, N, W)


# ══════════════════════════════════════════════════════════
# Internal implementation note
# ══════════════════════════════════════════════════════════

def lcmm(
    data:          pd.DataFrame,
    fixed:         str,
    subject:       str,
    ng:            int   = 1,
    mixture:       Optional[str] = None,
    random:        str   = "~ 1",
    classmb:       str   = "",
    nwg:           bool  = False,
    idiag:         bool  = False,
    cor:           Optional[str] = None,
    link:          str   = "linear",
    intnodes:      int   = 5,
    node_type:     str   = "quant",
    epsY:          float = 0.5,
    n_categories:  int   = 4,
    rep:           int   = 50,
    maxiter:       int   = 200,
    tol:           float = 1e-5,
    B:             Optional[FastLCMMResult] = None,
    device:        str   = "cuda",
    seed:          int   = 13,
    n_bootstrap:   int   = 0,
    verbose:       bool  = True,
    dtype:         str   = "auto",
) -> FastLCMMResult:
    """Fit a single-marker latent process mixed model with a link function."""

    validate_fit_controls(ng, rep, maxiter, tol)
    torch_dtype = _resolve_single_dtype(dtype)
    if isinstance(n_bootstrap, bool) or not isinstance(n_bootstrap, int) or n_bootstrap < 0:
        raise ValueError("n_bootstrap must be a nonnegative integer")
    if cor not in (None, "", False):
        raise ValueError("lcmm residual correlation is not implemented; use Gaussian hlme(cor=...)")

    # Internal implementation note
    link = link.lower()


    # Internal implementation note
    dev = torch.device(
        device if (device == "cuda" and
                   torch.cuda.is_available()) else "cpu")

    if verbose:
        gpu = (torch.cuda.get_device_name(0)
               if dev.type == "cuda" else "CPU")
        print(f"\n-- fastlcmm::lcmm -- link={link}"
              f"  device={gpu}")
        print(f"   ng={ng}, rep={rep}, maxiter={maxiter}")

    # Internal implementation note
    outcomes, time_col, degree, rand_sl = validate_formula(fixed, mixture, random, data, ng)
    if len(outcomes) != 1:
        raise ValueError("lcmm requires exactly one outcome")
    outcome_col = outcomes[0]
    if link == "thresholds" and rand_sl:
        raise ValueError("lcmm thresholds supports random='~ 1' only")
    cmb_cols = _parse_classmb_cols(classmb, data)

    # Ordinal threshold-link path
    category_values = None
    if link == "thresholds":
        unique_vals = sorted(data[outcome_col].dropna().unique())
        category_values = np.asarray(unique_vals)
        n_categories = len(unique_vals)
        if verbose:
            print(f"   Ordered outcome: {n_categories} categories"
                  f" {unique_vals[:5]}")
        # Internal implementation note
        cat_map = {v: i for i, v in enumerate(unique_vals)}
        data = data.copy()
        data[outcome_col] = data[outcome_col].map(cat_map)

    # Internal implementation note
    # Non-linear lcmm links operate on the observed outcome scale first:
    # g(Y) is modeled on the latent linear scale.  Standardizing Y before
    # beta/splines/threshold links breaks the link domain and can create
    # degenerate one-class solutions.
    tens = _prepare(data, subject, time_col, outcome_col,
                    degree, rand_sl, cmb_cols, dev,
                    y_mean=0.0, y_std=1.0, dtype=torch_dtype)

    p  = tens["n_fixed"]
    q  = tens["n_random"]
    N  = tens["N"]
    mb = tens["n_classmb"]

    link_kwargs = {}
    if link == "linear":
        link_kwargs["trainable"] = True
        y_raw = data[outcome_col].dropna().values.astype(np.float64)
    if link == "splines":
        link_kwargs["intnodes"] = intnodes
        link_kwargs["node_type"] = node_type
        # Internal implementation note
        y_raw = data[outcome_col].dropna().values.astype(np.float64)
    if link == "beta":
        link_kwargs["epsY"] = epsY
        y_raw = data[outcome_col].dropna().values.astype(np.float64)
    if link == "thresholds":
        link_kwargs["n_categories"] = n_categories

    # Internal implementation note
    init_kw = dict(K=ng, p=p, q=q, nwg=nwg, idiag=idiag,
                   n_classmb=mb, link=link, **link_kwargs)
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
    rep_diagnostics = []

    if verbose:
        print(f"\n   Running {total_rep} reps ...")

    def _fix_nonlinear_residual_scale(model):
        model.configure_constraints()

    def _fix_lcmm_class_prior(model):
        # Default classmb=~1 estimates unconditional K-1 class logits.
        model.configure_constraints()

    def _fit_one_lcmm(model, it, n_rep):
        """Run one LCMM optimizer start and return fit diagnostics."""
        return _fit_one(model, tens, maxiter, tol, verbose, it, n_rep, learning_rate=0.3)

    def _extract_link_params(model):
        link_fn = model.link_fn
        params = {"link": link}
        if hasattr(link_fn, "intercept") and hasattr(link_fn, "_scale"):
            params.update({
                "intercept": float(link_fn.intercept.detach().cpu()),
                "scale": float(link_fn._scale().detach().cpu()),
            })
        if hasattr(link_fn, "beta1"):
            params.update({
                "beta1": float(link_fn.beta1.detach().cpu()),
                "beta2": float(link_fn.beta2.detach().cpu()),
                "beta3": float(link_fn.beta3.detach().cpu()),
                "beta4": float(torch.exp(link_fn.log_beta4).detach().cpu()),
            })
        if hasattr(link_fn, "raw_coef"):
            params["raw_coef"] = link_fn.raw_coef.detach().cpu().numpy().copy()
        return params

    def _copy_link_params(model, params):
        if not params:
            return
        link_fn = model.link_fn
        with torch.no_grad():
            if hasattr(link_fn, "intercept") and "intercept" in params:
                link_fn.intercept.data.copy_(torch.as_tensor(
                    float(params["intercept"]), dtype=link_fn.intercept.dtype, device=link_fn.intercept.device))
                scale = max(abs(float(params.get("scale", 1.0))), 1e-6)
                link_fn.log_scale.data.copy_(torch.as_tensor(
                    math.log(scale), dtype=link_fn.log_scale.dtype, device=link_fn.log_scale.device))
            if hasattr(link_fn, "beta1") and "beta1" in params:
                link_fn.beta1.data.copy_(torch.as_tensor(
                    float(params["beta1"]), dtype=link_fn.beta1.dtype, device=link_fn.beta1.device))
                link_fn.beta2.data.copy_(torch.as_tensor(
                    float(params["beta2"]), dtype=link_fn.beta2.dtype, device=link_fn.beta2.device))
                link_fn.beta3.data.copy_(torch.as_tensor(
                    float(params["beta3"]), dtype=link_fn.beta3.dtype, device=link_fn.beta3.device))
                beta4 = max(abs(float(params.get("beta4", 1.0))), 1e-6)
                link_fn.log_beta4.data.copy_(torch.as_tensor(
                    math.log(beta4), dtype=link_fn.log_beta4.dtype, device=link_fn.log_beta4.device))
            if hasattr(link_fn, "raw_coef") and "raw_coef" in params:
                coef = torch.as_tensor(
                    params["raw_coef"], dtype=link_fn.raw_coef.dtype, device=link_fn.raw_coef.device)
                n = min(coef.numel(), link_fn.raw_coef.numel())
                link_fn.raw_coef.data[:n] = coef[:n]

    torch.manual_seed(int(seed))
    for r in range(total_rep):
        model = FastLCMMLink(**init_kw).to(device=dev, dtype=torch_dtype)
        _fix_nonlinear_residual_scale(model)
        _fix_lcmm_class_prior(model)

        if link in {"linear", "beta"}:
            model.link_fn.fit_range(y_raw)

        # Spline basis handling
        if link == "splines":
            model.link_fn.fit_knots(y_raw)

        if r == rep and B is not None:
            _copy_link_params(model, getattr(B, "_link_params", None))
            with torch.no_grad():
                linked_y = model.link_fn(tens["y"])
            _init_from_prev(model, B, tens, y_for_grouping=linked_y)
        else:
            _init_random(model)

        model.canonicalize_location()

        ll, conv, nit = _fit_one_lcmm(model, r, total_rep)
        rep_logliks.append(ll if math.isfinite(ll) else -np.inf)
        rep_diagnostics.append(dict(model._optimization_diagnostics, loglik=ll, conv=conv, niter=nit))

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
                            N, tens["W"])
                        selectable = bool(torch.mean(pp_tmp, dim=0).min().item() >= 0.01)
                if selectable and ll > best_ll:
                    best_ll    = ll
                    best_state = state
                    best_conv  = conv
                    best_niter = nit

    if best_state is None:
        if best_any_state is None:
            raise RuntimeError("All lcmm starting points failed; try increasing rep or simplifying the link/model.")
        best_ll = best_any_ll
        best_state = best_any_state
        best_conv = best_any_conv
        best_niter = best_any_niter

    # Internal implementation note
    bm = FastLCMMLink(**init_kw).to(device=dev, dtype=torch_dtype)
    _fix_nonlinear_residual_scale(bm)
    _fix_lcmm_class_prior(bm)
    bm.load_state_dict(best_state)
    bm.eval()

    # Fit-time link buffers are already part of the selected state. Prevent
    # rebuilding their data-dependent ranges/knots during curvature evaluation.
    for flag in ('_range_fitted', '_knots_fitted'):
        if hasattr(bm.link_fn, flag):
            setattr(bm.link_fn, flag, True)
    precision = None
    if not best_conv:
        from ._stationarity import polish_stationarity
        precision = polish_stationarity(bm, tens, tol)
        if precision is not None and precision.get('converged', False):
            with torch.no_grad():
                polished_pp = bm.posterior_probs(
                    tens['X'], tens['Z'], tens['y'], tens['time_obs'],
                    tens['subject_idx'], N, tens['W'])
                selectable = bool(torch.isfinite(polished_pp).all())
                if ng > 1:
                    selectable = bool(selectable and polished_pp.mean(0).min() >= 0.01)
            if selectable:
                best_ll = precision['loglik']
                best_state = deepcopy(bm.state_dict())
                best_conv = True
                best_niter += precision['iterations']
            else:
                bm.load_state_dict(best_state)
                precision['converged'] = False
                precision['diagnostics']['precision_polish_error'] = 'non-selectable polished candidate'
        if precision is not None and 'diagnostics' in precision:
            rep_diagnostics.append(dict(
                precision['diagnostics'], start_strategy='polish_best_selectable',
                loglik=precision['loglik'], conv=precision['converged'],
                niter=precision['iterations']))

    with torch.no_grad():
        pi_raw   = bm._pi(N, tens["W"], dev).cpu().numpy()
        beta_raw = bm._latent_beta().cpu().numpy()
        sig_raw  = torch.exp(bm.log_sigma).cpu().numpy()
        rv_list  = []
        for k in range(ng):
            if q == 1:
                rv_list.append(np.array([[
                    float(bm._d2(k).cpu()) * tens["y_std"]**2]]))
            else:
                rv_list.append(
                    _covariance_original(bm._D2x2(k).cpu().numpy(), tens["y_std"], tens["time_scale"]))
        ranef_var = np.stack(rv_list)
        pprob_t   = bm.posterior_probs(
            tens["X"], tens["Z"], tens["y"],
            tens["time_obs"], tens["subject_idx"],
            N, tens["W"])
        pprob_np  = pprob_t.cpu().numpy()

    ym, ys, ts = tens["y_mean"], tens["y_std"], tens["time_scale"]
    beta_orig  = _destandardize(beta_raw, ym, ys, ts, degree)
    sig_orig   = sig_raw * ys
    if len(sig_orig) == 1: sig_orig = np.repeat(sig_orig, ng)
    pi_global  = (pi_raw.mean(axis=0)
                  if pi_raw.ndim == 2 else pi_raw)

    # Internal implementation note
    n_pi = (ng - 1) * mb if mb > 0 else ng - 1
    n_sigma = 0
    n_beta  = ng*p - 1
    n_D     = q if idiag else q*(q+1)//2
    n_link  = bm.link_fn.n_params
    n_nwg = ng - 1 if nwg and ng > 1 else 0
    npm     = n_pi + n_beta + n_sigma + n_D + n_link + n_nwg

    bic      = -2*best_ll + npm*math.log(N)
    aic      = -2*best_ll + 2*npm
    assigned = pprob_np.argmax(axis=1)
    avg_pp   = float(pprob_np.max(axis=1).mean())

    pprob_df = pd.DataFrame(
        pprob_np,
        columns=[f"prob_class{k+1}" for k in range(ng)])
    pprob_df.insert(0, "subject_id", tens["subjects"])
    pprob_df.insert(1, "class", assigned + 1)

    if verbose:
        print(f"\n-- Best -- loglik={best_ll:.4f}"
              f"  BIC={bic:.4f}")
        for k in range(ng):
            n_k = int((assigned==k).sum())
            print(f"   Class {k+1}: pi={pi_global[k]:.3f}  n={n_k}")

    # Bootstrap standard-error calculation
    model_cfg = dict(degree=degree, random_slope=rand_sl,
                     classmb_cols=cmb_cols, init_kwargs=init_kw)
    fixef_se = None
    if n_bootstrap > 0:
        if verbose:
            print(f"\n   Bootstrap SE (B={n_bootstrap}) ...")
        # Bootstrap standard-error calculation
        fixef_se = _bootstrap_se(
            data, subject, time_col, outcome_col,
            best_state, tens, model_cfg,
            n_bootstrap, 50, tol, dev, verbose, model_factory=FastLCMMLink, seed=seed)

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
    result._link_params = _extract_link_params(bm)
    result._model_kind = "lcmm"
    result._model_config = init_kw
    result._model_state = {name: value.detach().cpu().clone() for name, value in bm.state_dict().items()}
    result._loglik_scaled = best_ll
    result._loglik_scale = "original"
    result._covariance_time_scale_corrected = True
    result._category_values = category_values
    result.rep_diagnostics = rep_diagnostics
    result.bootstrap_diagnostics = model_cfg.get("bootstrap_diagnostics", {})
    result.optimization_notes = {
        "seed": int(seed),
        "seed_strategy": "single_cpu_rng_stream",
        "rep": int(rep),
        "maxiter": int(maxiter),
        "link": link,
        "precision_polish": (
            precision.get('diagnostics', precision).get('precision_polish', 'none')
            if precision is not None else 'none'
        ),
    }
    return result
