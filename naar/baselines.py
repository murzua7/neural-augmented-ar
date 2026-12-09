"""Classical econometric baselines: univariate AR(p) and conjugate Minnesota BVAR(p).

Implements ordinary least squares AR(p) and Litterman (1986) conjugate Minnesota
Bayesian VAR(p) with explicit spectral-radius stabilization.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from naar.data import reject_non_finite


@dataclass(frozen=True)
class MinnesotaBVARConfig:
    """Default Litterman (1986) Minnesota prior hyperparameters."""

    lags: int = 4
    lam_tight: float = 0.25
    lam_decay: float = 1.0
    lam_cross: float = 0.5
    own_lag1_prior_mean: float | tuple[float, ...] = (0.0, 0.0, 0.0, 0.90, 0.90)
    max_spectral_radius: float = 0.98


@dataclass(frozen=True)
class FittedBVAR:
    """Estimated Minnesota BVAR posterior mean and innovation covariance."""

    coef: np.ndarray  # [1 + p*K, K]
    sigma: np.ndarray  # [K, K]
    lags: int
    n_vars: int
    mu: np.ndarray  # [K]
    sd: np.ndarray  # [K]


@dataclass(frozen=True)
class FittedAR:
    """Equation-by-equation univariate ridge-regularized AR(p) with stability cap."""

    coef: np.ndarray  # [1 + p, K]
    lags: int
    n_vars: int
    mu: np.ndarray  # [K]
    sd: np.ndarray  # [K]


def _companion_spectral_radius(lag_mats: list[np.ndarray]) -> float:
    p = len(lag_mats)
    k = lag_mats[0].shape[0]
    comp = np.zeros((p * k, p * k), dtype=np.float64)
    for idx, mat in enumerate(lag_mats):
        comp[:k, idx * k : (idx + 1) * k] = mat
    if p > 1:
        comp[k:, :-k] = np.eye((p - 1) * k, dtype=np.float64)
    return float(np.max(np.abs(np.linalg.eigvals(comp))))


def fit_minnesota_bvar(
    y_train: np.ndarray,
    cfg: MinnesotaBVARConfig | None = None,
    *,
    sample_weights: np.ndarray | None = None,
) -> FittedBVAR:
    """Fit conjugate Minnesota-prior BVAR(p) strictly on `y_train` (`[T, K]`)."""
    if cfg is None:
        cfg = MinnesotaBVARConfig()
    y = reject_non_finite(y_train, "bvar.y_train")
    if y.ndim != 2:
        raise ValueError(f"Expected 2D array [T, K], got shape {y.shape}.")
    t_len, k = y.shape
    p = cfg.lags
    if t_len <= p + 2:
        raise ValueError(f"Need > {p + 2} observations for BVAR({p}), got {t_len}.")

    if sample_weights is not None:
        sw = reject_non_finite(sample_weights, "bvar.sample_weights").reshape(-1)
        if sw.shape != (t_len,) or np.any(sw <= 0.0):
            raise ValueError(f"sample_weights must be positive length {t_len}.")
        w_norm = sw / float(np.sum(sw))
        mu = np.sum(y * w_norm[:, None], axis=0)
        sd = np.maximum(np.sqrt(np.sum(((y - mu) ** 2) * w_norm[:, None], axis=0)), 1e-6)
    else:
        sw = np.ones(t_len, dtype=np.float64)
        mu = np.mean(y, axis=0)
        sd = np.maximum(np.std(y, axis=0), 1e-6)
    z = (y - mu) / sd

    ar1_sigmas = np.ones(k, dtype=np.float64)
    w_ar_sqrt = np.sqrt(sw[1:])
    for i in range(k):
        x_i = np.column_stack([np.ones(t_len - 1), z[:-1, i]])
        b_i = np.linalg.lstsq(x_i * w_ar_sqrt[:, None], z[1:, i] * w_ar_sqrt, rcond=None)[0]
        resid_i = (z[1:, i] - x_i @ b_i) * w_ar_sqrt
        ar1_sigmas[i] = max(float(np.sqrt(np.sum(resid_i**2) / np.sum(sw[1:]))), 1e-3)

    rows_x = []
    for t in range(p, t_len):
        lag_vec = np.concatenate([z[t - lag] for lag in range(1, p + 1)])
        rows_x.append(np.concatenate([[1.0], lag_vec]))
    x_mat = np.asarray(rows_x, dtype=np.float64)
    y_mat = z[p:]
    w_reg = sw[p:]
    w_sqrt = np.sqrt(w_reg)
    xw = x_mat * w_sqrt[:, None]
    yw = y_mat * w_sqrt[:, None]

    n_reg = 1 + p * k
    coef = np.zeros((n_reg, k), dtype=np.float64)
    xtx = xw.T @ xw
    xty = xw.T @ yw

    if isinstance(cfg.own_lag1_prior_mean, (tuple, list)):
        lag1_means = (
            tuple(float(v) for v in cfg.own_lag1_prior_mean)
            if len(cfg.own_lag1_prior_mean) == k
            else tuple(0.0 for _ in range(k))
        )
    else:
        lag1_means = tuple(float(cfg.own_lag1_prior_mean) for _ in range(k))

    for eq in range(k):
        prior_mean = np.zeros(n_reg, dtype=np.float64)
        prior_mean[1 + eq] = lag1_means[eq]
        prior_prec = np.zeros(n_reg, dtype=np.float64)
        prior_prec[0] = 1e-6
        for lag in range(1, p + 1):
            for j in range(k):
                idx = 1 + (lag - 1) * k + j
                shrink = 1.0 if j == eq else cfg.lam_cross
                var_prior = (
                    (cfg.lam_tight * shrink / (lag**cfg.lam_decay)) ** 2
                    * (ar1_sigmas[eq] / ar1_sigmas[j]) ** 2
                )
                prior_prec[idx] = 1.0 / max(var_prior, 1e-10)
        rhs = xty[:, eq] + prior_prec * prior_mean
        coef[:, eq] = np.linalg.solve(xtx + np.diag(prior_prec), rhs)

    lag_mats = [coef[1 + lag * k : 1 + (lag + 1) * k].T for lag in range(p)]
    rho = _companion_spectral_radius(lag_mats)
    if rho > cfg.max_spectral_radius:
        scale = (cfg.max_spectral_radius - 0.02) / rho
        for lag in range(p):
            coef[1 + lag * k : 1 + (lag + 1) * k] *= scale ** (lag + 1)

    resid_w = (y_mat - x_mat @ coef) * w_sqrt[:, None]
    dof = max(float(np.sum(w_reg)) - n_reg, 1.0)
    sigma = (resid_w.T @ resid_w) / dof + 1e-8 * np.eye(k, dtype=np.float64)
    sigma = 0.5 * (sigma + sigma.T)
    return FittedBVAR(
        coef=reject_non_finite(coef, "bvar.coef"),
        sigma=reject_non_finite(sigma, "bvar.sigma"),
        lags=p,
        n_vars=k,
        mu=mu,
        sd=sd,
    )


def bvar_forecast(model: FittedBVAR, y_hist: np.ndarray, *, horizon: int = 8) -> np.ndarray:
    """Produce unconditional `horizon`-step forecasts `[horizon, K]` in original units."""
    hist = reject_non_finite(y_hist, "bvar.y_hist")
    if hist.shape[0] < model.lags or hist.shape[1] != model.n_vars:
        raise ValueError(f"Incompatible y_hist shape {hist.shape} for BVAR({model.lags}).")
    z_hist = (hist - model.mu) / model.sd
    buf = [z_hist[-1 - lag].copy() for lag in range(model.lags)]
    preds = np.empty((horizon, model.n_vars), dtype=np.float64)
    for h in range(horizon):
        x_t = np.concatenate([[1.0], *buf])
        z_next = x_t @ model.coef
        preds[h] = z_next * model.sd + model.mu
        buf = [z_next, *buf[:-1]]
    return reject_non_finite(preds, "bvar.forecast")


def fit_ar(
    y_train: np.ndarray,
    *,
    lags: int = 1,
    ridge: float = 1e-2,
    max_spectral_radius: float = 0.98,
) -> FittedAR:
    """Fit independent univariate AR(p) per column with light ridge and Schur stabilization."""
    y = reject_non_finite(y_train, "ar.y_train")
    if y.ndim != 2:
        raise ValueError(f"Expected 2D array [T, K], got shape {y.shape}.")
    t_len, k = y.shape
    if t_len <= lags + 2:
        raise ValueError(f"Need > {lags + 2} observations for AR({lags}), got {t_len}.")
    mu = np.mean(y, axis=0)
    sd = np.maximum(np.std(y, axis=0), 1e-6)
    z = (y - mu) / sd

    coef = np.zeros((1 + lags, k), dtype=np.float64)
    reg = np.diag([1e-6, *[ridge * (lag**2) for lag in range(1, lags + 1)]])
    for col in range(k):
        lag_cols = [z[lags - lag : t_len - lag, col] for lag in range(1, lags + 1)]
        x_mat = np.column_stack([np.ones(t_len - lags), *lag_cols])
        y_vec = z[lags:, col]
        beta = np.linalg.solve(x_mat.T @ x_mat + reg, x_mat.T @ y_vec)
        phis = beta[1:]
        comp = np.zeros((lags, lags), dtype=np.float64)
        comp[0, :] = phis
        if lags > 1:
            comp[1:, :-1] = np.eye(lags - 1, dtype=np.float64)
        rho = float(np.max(np.abs(np.linalg.eigvals(comp))))
        if rho > max_spectral_radius:
            scale = (max_spectral_radius - 0.02) / rho
            for lag in range(lags):
                beta[1 + lag] *= scale ** (lag + 1)
        coef[:, col] = beta
    return FittedAR(
        coef=reject_non_finite(coef, "ar.coef"),
        lags=lags,
        n_vars=k,
        mu=mu,
        sd=sd,
    )


def ar_forecast(model: FittedAR, y_hist: np.ndarray, *, horizon: int = 8) -> np.ndarray:
    """Produce iterative `horizon`-step univariate AR(p) forecasts `[horizon, K]`."""
    hist = reject_non_finite(y_hist, "ar.y_hist")
    if hist.shape[0] < model.lags or hist.shape[1] != model.n_vars:
        raise ValueError(f"Incompatible y_hist shape {hist.shape} for AR({model.lags}).")
    z_hist = (hist - model.mu) / model.sd
    buf = [z_hist[-1 - lag].copy() for lag in range(model.lags)]
    preds = np.empty((horizon, model.n_vars), dtype=np.float64)
    for h in range(horizon):
        z_next = model.coef[0].copy()
        for lag in range(model.lags):
            z_next = z_next + model.coef[1 + lag] * buf[lag]
        preds[h] = z_next * model.sd + model.mu
        buf = [z_next, *buf[:-1]]
    return reject_non_finite(preds, "ar.forecast")
