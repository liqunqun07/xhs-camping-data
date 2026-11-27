# -*- coding: utf-8 -*-
"""Batch B shared estimation library.

Estimators:
- nb():           Poisson QMLE + author-clustered robust sandwich (Stata small-sample adjustment)
- frac_logit():   Fractional logit (star / (star + like)) IRLS + clustered sandwich
- ols_cluster():  OLS + author-clustered sandwich
- watchdog():     Per-script timeout guard (macOS lacks timeout command)

BLAS single-thread convention: enforced upon module import.
"""
import _tf_guard
import os, signal, traceback, warnings

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np
import pandas as pd
from scipy.special import gammaln as _gammaln
from scipy import stats as _sst

warnings.filterwarnings("ignore")


def watchdog(seconds=1500):
    """Process-level timeout protection: prints stack trace and exits with 124 upon timeout."""
    def _handler(signum, frame):
        traceback.print_stack()
        print(f"[watchdog] Timed out after {seconds}s, exiting forcibly", flush=True)
        os._exit(124)
    signal.signal(signal.SIGALRM, _handler)
    signal.alarm(int(seconds))


def _design(formula, data, off=None):
    """Construct patsy design matrix + offset vector (off column already in log scale)."""
    import patsy
    yv, Xdf = patsy.dmatrices(formula, data, return_type="dataframe")
    X = np.asarray(Xdf, float)
    y = np.asarray(yv).ravel()
    off_arr = np.asarray(data.loc[Xdf.index, off], float) if off is not None else np.zeros(len(y))
    names = list(Xdf.columns)
    # Drop zero-variance columns while explicitly preserving the Intercept
    keep = np.array([(nm == "Intercept") or not np.isclose(v, 0.0)
                     for nm, v in zip(names, X.var(axis=0))])
    if not keep.all():
        names = [n for n, k in zip(names, keep) if k]
        X = X[:, keep]
    return y, X, off_arr, names, Xdf.index


def _pois_irls(y, X, off_arr, maxiter=50):
    """Poisson IRLS with bounded step halving to prevent infinite loops."""
    b = np.zeros(X.shape[1])
    for _ in range(maxiter):
        mu = np.exp(np.clip(X @ b + off_arr, -30, 30))
        XTWX = X.T @ (X * mu[:, None]) + 1e-9 * np.eye(X.shape[1])
        rhs = X.T @ (y - mu)
        try:
            step = np.linalg.solve(XTWX, rhs)
        except np.linalg.LinAlgError:
            step = np.linalg.lstsq(XTWX, rhs, rcond=None)[0]
        for _h in range(60):
            if not np.all(np.isfinite(step)) or np.max(np.abs(step)) <= 5:
                break
            step = step / 2
        if not np.all(np.isfinite(step)):
            step = np.zeros_like(step)
        b = b + step
        if np.max(np.abs(step)) < 1e-8:
            break
    mu = np.exp(np.clip(X @ b + off_arr, -30, 30))
    with np.errstate(divide="ignore", invalid="ignore"):
        ll = float(np.sum(y * np.log(mu) - mu - _gammaln(y + 1)))
    return b, (ll if np.isfinite(ll) else -np.inf)


def _fit_core(formula, data, off, weights_fn, cluster_col="author_id",
              irls=_pois_irls, tag="pois", quiet=False, maxiter=50):
    """Core fitting path: IRLS solves beta -> bread weights -> clustered sandwich -> results."""
    import time as _time
    t0 = _time.time()
    y, X, off_arr, names, idx = _design(formula, data, off)
    k = X.shape[1]
    b, conv = irls(y, X, off_arr, maxiter=maxiter)
    mu = _mean_fn(tag)(y, X, b, off_arr)
    W = weights_fn(mu)
    H = X.T @ (X * W[:, None])
    svals = np.linalg.svd(H, compute_uv=False)
    Hinv = np.linalg.pinv(H)
    sc = X * (y - mu)[:, None]
    gdf = pd.DataFrame(sc, columns=names, index=idx)
    gdf["__g"] = data.loc[idx, cluster_col].values
    G = gdf["__g"].nunique()
    ug = gdf.groupby("__g").sum().values
    c = (G / (G - 1)) * ((len(y) - 1) / (len(y) - k))
    V = c * (Hinv @ (ug.T @ ug) @ Hinv)
    se = np.sqrt(np.clip(np.diag(V), 0, None))
    zz = np.where(se > 0, b / se, 0.0)
    pv = 2 * _sst.norm.sf(np.abs(zz))
    if not quiet:
        print(f"  [fit:{tag}] n={len(y)} p={k} conv={conv} "
              f"{_time.time()-t0:.1f}s | {formula[:52]}", flush=True)
        if np.abs(b).max() > 5:
            print(f"  [warn] |coef|max={np.abs(b).max():.1f} possible separation; interpret cautiously", flush=True)
        if len(svals) and svals[0] > 0 and svals[-1] < svals[0] * 1e-13:
            print(f"  [warn] H ill-conditioned (cond={svals[0]/max(svals[-1],1e-300):.2e}); interpret SE cautiously", flush=True)
        if not conv:
            print("  [warn] IRLS did not converge; interpret SE cautiously", flush=True)

    class R:
        pass
    r = R()
    r.params = pd.Series(b, index=names)
    r.bse = pd.Series(se, index=names)
    r.pvalues = pd.Series(pv, index=names)
    r.cov = pd.DataFrame(V, index=names, columns=names)
    r.nobs = len(y)
    r.names = names
    return r


def _pois_mean(y, X, b, off_arr):
    return np.exp(np.clip(X @ b + off_arr, -30, 30))


def _binom_mean(y, X, b, off_arr):
    from scipy.special import expit
    return expit(np.clip(X @ b + off_arr, -30, 30))


def _mean_fn(tag):
    return _pois_mean if tag == "pois" else _binom_mean


def nb(formula, data, off=None, cluster_col="author_id", quiet=False):
    """Poisson QMLE + cluster-robust SE."""
    return _fit_core(formula, data, off, lambda mu: mu, cluster_col, _pois_irls,
                     "pois", quiet)


def _frac_dev(y, X, off_arr, b):
    from scipy.special import expit
    mu = np.clip(expit(np.clip(X @ b + off_arr, -30, 30)), 1e-10, 1 - 1e-10)
    return float(-np.sum(y * np.log(mu) + (1 - y) * np.log(1 - mu)))


def _frac_irls(y, X, off_arr, maxiter=50):
    """Fractional logit IRLS (binomial deviance weight mu*(1-mu) with step-halving safeguard)."""
    from scipy.special import expit
    p = X.shape[1]
    b = np.zeros(p)
    conv = False
    dev = _frac_dev(y, X, off_arr, b)
    for _ in range(maxiter):
        eta = X @ b + off_arr
        mu = np.clip(expit(np.clip(eta, -30, 30)), 1e-10, 1 - 1e-10)
        w = mu * (1 - mu)
        z = eta + (y - mu) / w - off_arr
        XTWX = X.T @ (X * w[:, None]) + 1e-10 * np.eye(p)
        rhs = X.T @ (w * z)
        try:
            b_new = np.linalg.solve(XTWX, rhs)
        except np.linalg.LinAlgError:
            b_new = np.linalg.lstsq(XTWX, rhs, rcond=None)[0]
        if not np.all(np.isfinite(b_new)):
            break
        dev_new = _frac_dev(y, X, off_arr, b_new)
        _h = 0
        while (not np.isfinite(dev_new)) or dev_new > dev:
            b_new = (b_new + b) / 2
            dev_new = _frac_dev(y, X, off_arr, b_new)
            _h += 1
            if _h > 30:
                b_new = b
                dev_new = dev
                break
        step = float(np.max(np.abs(b_new - b)))
        rel = abs(dev - dev_new) / (abs(dev) + 1.0)
        b, dev = b_new, dev_new
        if step < 1e-10 or rel < 1e-8:
            conv = True
            break
    return b, conv


def frac_logit(formula, data, cluster_col="author_id", quiet=False):
    """Fractional logit (Papke-Wooldridge) + clustered sandwich; weight mu*(1-mu)."""
    return _fit_core(formula, data, None, lambda mu: mu * (1 - mu), cluster_col,
                     _frac_irls, "frac", quiet)


def ols_cluster(formula, data, cluster_col="author_id", quiet=False):
    """OLS + clustered sandwich (Stata small-sample adjustment)."""
    y, X, _, names, idx = _design(formula, data)
    n, k = X.shape
    XtX_inv = np.linalg.pinv(X.T @ X)
    beta = XtX_inv @ (X.T @ y)
    e = y - X @ beta
    gdf = pd.DataFrame(X * e[:, None], columns=names, index=idx)
    gdf["__g"] = data.loc[idx, cluster_col].values
    G = gdf["__g"].nunique()
    ug = gdf.groupby("__g").sum().values
    c = (G / (G - 1)) * ((n - 1) / (n - k))
    V = c * (XtX_inv @ (ug.T @ ug) @ XtX_inv)
    se = np.sqrt(np.clip(np.diag(V), 0, None))
    zz = np.where(se > 0, beta / se, 0.0)
    pv = 2 * _sst.norm.sf(np.abs(zz))
    if not quiet:
        print(f"  [fit:ols] n={n} p={k} | {formula[:52]}", flush=True)

    class R:
        pass
    r = R()
    r.params = pd.Series(beta, index=names)
    r.bse = pd.Series(se, index=names)
    r.pvalues = pd.Series(pv, index=names)
    r.cov = pd.DataFrame(V, index=names, columns=names)
    r.nobs = n
    r.names = names
    return r


def term_ci(r, prefix, irr=True):
    """Extract coefficient row by prefix, compatible with patsy suffixes."""
    cand = [nm for nm in r.params.index if nm == prefix or nm.startswith(prefix)]
    out = []
    for nm in cand:
        b, se, p = r.params[nm], r.bse[nm], r.pvalues[nm]
        lo, hi = b - 1.96 * se, b + 1.96 * se
        out.append({"term": nm, "coef": round(float(b), 4),
                    "irr": round(float(np.exp(b)), 4) if irr else round(float(b), 4),
                    "ci_low": round(float(np.exp(lo)), 4) if irr else round(float(lo), 4),
                    "ci_high": round(float(np.exp(hi)), 4) if irr else round(float(hi), 4),
                    "p": float(p), "n": int(r.nobs)})
    return out
