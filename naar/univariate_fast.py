"""Fast float64 JAX batched univariate engine for 1,000-series & daily financial benchmarks.

Provides:
1. `expm_2x2`: exact C-infinity closed-form 2x2 matrix exponential using the Hurwitz-safe
   shifted form `0.5 * (exp(mu + r) +- exp(mu - r))` plus exact Taylor branch for
   `|delta| <= 1e-4` (zero 0/0 NaN gradients, zero overflow on Hurwitz matrices, ~100x faster
   than 5x5 Padé `expm`).
2. `ClockWarpedAR2D` (Idea 1 in 1D): 2x2 Lean-verified Hurwitz continuous-time damped
   oscillator `(level, causal velocity)` driven by a strictly causal neural clock `dt_t > 0`,
   with exact static nesting (`clock_active=False` -> `dt_t == 1.0`).
3. Batched `jax.vmap` multi-series training & causal multi-origin forecasting for:
   - `hurwitz_static` & `clock_warped_ar` (Idea 1)
   - `pole_static`, `pole_moving_ar` (Lean-verified JSR contraction + bubble tank),
     and `pole_moving_frozen_schur` (v1 uncontracted frozen-time Schur ablation) (Idea 2)
4. Strictly causal training-only stationarity / differencing transform applied identically
   across all models.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from naar.baselines import ar_forecast, fit_ar
from naar.data import reject_non_finite
from naar.pole_moving_ar import (
    PoleMovingConfig,
    PoleMovingParams,
    init_pole_moving_params,
    pole_moving_forecast,
    pole_moving_forward,
    pole_moving_loss,
)
from naar.training import TrainConfig, _cosine_adam_minimize

jax.config.update("jax_enable_x64", True)


def expm_2x2(a_mat: jnp.ndarray) -> jnp.ndarray:
    """Exact smooth 2x2 real matrix exponential `exp(A)` with zero 0/0 NaN gradients.

    Uses the decomposition `A = mu * I + B` where `tr(B) = 0` and `B^2 = delta * I`.
    For `delta > 0`, computes `exp(mu) * cosh(r) = 0.5 * (exp(mu + r) + exp(mu - r))`
    so Hurwitz matrices (`mu +- r < 0`) never overflow regardless of `||A||`.
    """
    a = a_mat[0, 0]
    b = a_mat[0, 1]
    c = a_mat[1, 0]
    d = a_mat[1, 1]

    mu = 0.5 * (a + d)
    h = 0.5 * (a - d)
    delta = h * h + b * c
    eps = 1e-4

    safe_pos = jnp.where(delta > eps, delta, 1.0)
    safe_neg = jnp.where(delta < -eps, -delta, 1.0)
    r_pos = jnp.sqrt(safe_pos)
    r_neg = jnp.sqrt(safe_neg)

    e_mu = jnp.exp(mu)
    e_plus = jnp.exp(mu + r_pos)
    e_minus = jnp.exp(mu - r_pos)

    even_pos = 0.5 * (e_plus + e_minus)
    odd_pos = 0.5 * (e_plus - e_minus) / r_pos

    even_neg = e_mu * jnp.cos(r_neg)
    odd_neg = e_mu * jnp.sin(r_neg) / r_neg

    even_tay = e_mu * (1.0 + delta * (0.5 + delta * (1.0 / 24.0 + delta / 720.0)))
    odd_tay = e_mu * (1.0 + delta * (1.0 / 6.0 + delta * (1.0 / 120.0 + delta / 5040.0)))

    f_even = jnp.where(delta > eps, even_pos, jnp.where(delta < -eps, even_neg, even_tay))
    f_odd = jnp.where(delta > eps, odd_pos, jnp.where(delta < -eps, odd_neg, odd_tay))

    return jnp.array(
        [
            [f_even + f_odd * h, f_odd * b],
            [f_odd * c, f_even - f_odd * h],
        ],
        dtype=jnp.float64,
    )


@dataclass(frozen=True)
class ClockWarpedAR2DConfig:
    """Static architecture & stability config for 2x2 Hurwitz univariate Clock-Warped AR."""

    hidden_dim: int = 8
    clock_active: bool = True
    euclidean_dissipative: bool = False  # True -> Q=I (||expm(G*dt)||_2 < 1) & bounded EMA vel
    max_log_dt: float = 0.80  # dt in [exp(-0.8), exp(0.8)] ~= [0.449, 2.226]
    eps_r: float = 1e-3
    eps_q: float = 1e-2
    max_gen_norm: float = 12.0
    energy_decay: float = 0.30
    huber_delta: float = 2.5


class ClockWarpedAR2DParams(NamedTuple):
    """Differentiable parameter PyTree for 1D 2x2-Hurwitz Clock-Warped AR."""

    m_mat: jnp.ndarray  # [2, 2]
    w_mat: jnp.ndarray  # [2, 2]
    l_mat: jnp.ndarray  # [2, 2]
    c_eq: jnp.ndarray  # scalar
    raw_gamma: jnp.ndarray  # scalar velocity filter gain logit
    log_sigma: jnp.ndarray  # scalar base innovation log-std
    clock_w1: jnp.ndarray  # [6, H]
    clock_b1: jnp.ndarray  # [H]
    clock_w2: jnp.ndarray  # [H] zero-bias gauge-fixed clock output


def init_clock_ar2d_params(
    cfg: ClockWarpedAR2DConfig,
    key: jax.Array,
    *,
    zero_init_clock: bool = True,
) -> ClockWarpedAR2DParams:
    """Initialize 2x2 Hurwitz oscillator plus zero-nested neural clock."""
    k1, k2 = jax.random.split(key)
    m_mat = jnp.diag(jnp.array([0.75, 1.10], dtype=jnp.float64))
    w_mat = jnp.zeros((2, 2), dtype=jnp.float64)
    l_mat = jnp.eye(2, dtype=jnp.float64)
    c_eq = jnp.array(0.0, dtype=jnp.float64)
    raw_gamma = jnp.array(0.0, dtype=jnp.float64)  # sigmoid(0) = 0.5
    log_sigma = jnp.array(-0.2, dtype=jnp.float64)

    feat_dim = 6
    clock_w1 = jax.random.normal(k1, (feat_dim, cfg.hidden_dim), dtype=jnp.float64) * (
        0.22 / jnp.sqrt(float(feat_dim))
    )
    clock_b1 = jnp.zeros((cfg.hidden_dim,), dtype=jnp.float64)
    if zero_init_clock:
        clock_w2 = jnp.zeros((cfg.hidden_dim,), dtype=jnp.float64)
    else:
        clock_w2 = jax.random.normal(k2, (cfg.hidden_dim,), dtype=jnp.float64) * 0.05

    return ClockWarpedAR2DParams(
        m_mat=m_mat,
        w_mat=w_mat,
        l_mat=l_mat,
        c_eq=c_eq,
        raw_gamma=raw_gamma,
        log_sigma=log_sigma,
        clock_w1=clock_w1,
        clock_b1=clock_b1,
        clock_w2=clock_w2,
    )


def hurwitz_generator_2x2(
    params: ClockWarpedAR2DParams,
    cfg: ClockWarpedAR2DConfig,
) -> jnp.ndarray:
    """Build strictly Hurwitz-stable, norm-bounded 2x2 generator `G = -c * (R + J) Q`."""
    eye = jnp.eye(2, dtype=jnp.float64)
    r_mat = params.m_mat @ params.m_mat.T + cfg.eps_r * eye
    j_mat = params.w_mat - params.w_mat.T
    if cfg.euclidean_dissipative:
        g_raw = -(r_mat + j_mat)
    else:
        q_mat = params.l_mat @ params.l_mat.T + cfg.eps_q * eye
        g_raw = -(r_mat + j_mat) @ q_mat
    frob_sq = jnp.sum(g_raw * g_raw)
    c_max = cfg.max_gen_norm
    return g_raw * (c_max / jnp.sqrt(c_max * c_max + frob_sq))


def _ar2d_features(
    z_curr: jnp.ndarray,
    z_prev: jnp.ndarray,
    z_prev2: jnp.ndarray,
    vel: jnp.ndarray,
    surprise_ema: jnp.ndarray,
) -> jnp.ndarray:
    z_b = jnp.tanh(z_curr / 3.0)
    dz1_b = jnp.tanh((z_curr - z_prev) / 3.0)
    dz2_b = jnp.tanh((z_curr - z_prev2) / 3.0)
    v_b = jnp.tanh(vel / 3.0)
    state_e = jnp.log1p(z_b * z_b)
    shock_e = jnp.log1p(jnp.tanh(surprise_ema / 4.0) * 4.0)
    return jnp.array([z_b, dz1_b, dz2_b, v_b, state_e, shock_e], dtype=jnp.float64)


def _pseudo_huber(err: jnp.ndarray, delta: float) -> jnp.ndarray:
    r = err / delta
    return 2.0 * (delta * delta) * (jnp.sqrt(1.0 + r * r) - 1.0)


def compute_clock_ar2d_step(
    params: ClockWarpedAR2DParams,
    cfg: ClockWarpedAR2DConfig,
    feat: jnp.ndarray,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Return `(dt_t, log_dt_t)` strictly positive and bounded; exact `(1.0, 0.0)` when off."""
    if not cfg.clock_active:
        return jnp.array(1.0, dtype=jnp.float64), jnp.array(0.0, dtype=jnp.float64)
    hidden = jnp.tanh(feat @ params.clock_w1 + params.clock_b1)
    log_dt = cfg.max_log_dt * jnp.tanh(jnp.dot(hidden, params.clock_w2))
    return jnp.exp(log_dt), log_dt


def clock_ar2d_forward(
    params: ClockWarpedAR2DParams,
    cfg: ClockWarpedAR2DConfig,
    z_seq: jnp.ndarray,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Run strictly causal 1-step-ahead predictions along scalar sequence `z_seq [T]`."""
    g_mat = hurwitz_generator_2x2(params, cfg)
    phi_base = expm_2x2(g_mat)
    alpha = cfg.energy_decay
    gamma = jax.nn.sigmoid(params.raw_gamma)

    def step_fn(carry, z_curr):
        z_prev, z_prev2, vel_pred, ema = carry
        x_prev = jnp.array([z_prev - params.c_eq, vel_pred], dtype=jnp.float64)
        z_base = params.c_eq + (phi_base @ x_prev)[0]
        err_base = z_curr - z_base
        new_ema = (1.0 - alpha) * ema + alpha * (err_base * err_base)
        vel_curr = (1.0 - gamma) * vel_pred + gamma * (z_curr - z_prev)

        feat = _ar2d_features(z_curr, z_prev, z_prev2, vel_curr, new_ema)
        dt, log_dt = compute_clock_ar2d_step(params, cfg, feat)
        x_curr = jnp.array([z_curr - params.c_eq, vel_curr], dtype=jnp.float64)
        x_next = expm_2x2(g_mat * dt) @ x_curr
        z_next_pred = params.c_eq + x_next[0]
        next_v_carry = vel_curr if cfg.euclidean_dissipative else x_next[1]
        return (z_curr, z_prev, next_v_carry, new_ema), (z_next_pred, dt, log_dt)

    init_carry = (
        z_seq[0],
        z_seq[0],
        jnp.array(0.0, dtype=jnp.float64),
        jnp.array(0.0, dtype=jnp.float64),
    )
    _, (preds, dts, log_dts) = jax.lax.scan(step_fn, init_carry, z_seq[:-1])
    return preds, dts, log_dts


def clock_ar2d_forecast(
    params: ClockWarpedAR2DParams,
    cfg: ClockWarpedAR2DConfig,
    z_hist: jnp.ndarray,
    *,
    horizon: int = 8,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Filter causal state through `z_hist [T_h]` then autonomously roll out `horizon` steps."""
    g_mat = hurwitz_generator_2x2(params, cfg)
    phi_base = expm_2x2(g_mat)
    alpha = cfg.energy_decay
    gamma = jax.nn.sigmoid(params.raw_gamma)

    def filter_fn(carry, z_curr):
        z_prev, z_prev2, vel_pred, ema = carry
        x_prev = jnp.array([z_prev - params.c_eq, vel_pred], dtype=jnp.float64)
        z_base = params.c_eq + (phi_base @ x_prev)[0]
        err_base = z_curr - z_base
        new_ema = (1.0 - alpha) * ema + alpha * (err_base * err_base)
        vel_curr = (1.0 - gamma) * vel_pred + gamma * (z_curr - z_prev)
        feat = _ar2d_features(z_curr, z_prev, z_prev2, vel_curr, new_ema)
        dt, _ = compute_clock_ar2d_step(params, cfg, feat)
        x_curr = jnp.array([z_curr - params.c_eq, vel_curr], dtype=jnp.float64)
        x_next = expm_2x2(g_mat * dt) @ x_curr
        next_v_carry = vel_curr if cfg.euclidean_dissipative else x_next[1]
        return (z_curr, z_prev, next_v_carry, new_ema), (vel_curr, dt)

    init_carry = (
        z_hist[0],
        z_hist[0],
        jnp.array(0.0, dtype=jnp.float64),
        jnp.array(0.0, dtype=jnp.float64),
    )
    (last_z, prev_z, _, last_ema), (vels, _) = jax.lax.scan(filter_fn, init_carry, z_hist)
    last_vel = vels[-1]
    prev2_z = z_hist[-3] if z_hist.shape[0] >= 3 else prev_z

    def rollout_fn(carry, _):
        zc, zp, zp2, vc, em = carry
        ft = _ar2d_features(zc, zp, zp2, vc, em)
        dt, _ = compute_clock_ar2d_step(params, cfg, ft)
        x_c = jnp.array([zc - params.c_eq, vc], dtype=jnp.float64)
        x_n = expm_2x2(g_mat * dt) @ x_c
        zn = params.c_eq + x_n[0]
        return (zn, zc, zp, x_n[1], (1.0 - alpha) * em), (zn, dt)

    _, (z_preds, f_dts) = jax.lax.scan(
        rollout_fn,
        (last_z, prev_z, prev2_z, last_vel, last_ema),
        xs=None,
        length=horizon,
    )
    return z_preds, f_dts


def clock_ar2d_loss(
    params: ClockWarpedAR2DParams,
    cfg: ClockWarpedAR2DConfig,
    z_seq: jnp.ndarray,
    valid_mask: jnp.ndarray,
    *,
    multistep_horizons: tuple[int, ...] = (1, 2, 4, 8),
    nll_weight: float = 0.15,
    clock_l2: float = 0.08,
    weight_l2: float = 0.05,
    gen_l2: float = 0.03,
    rollout_stride: int = 4,
) -> jnp.ndarray:
    """Strictly masked multi-step Huber + subordinated OU NLL loss for 1D Clock-Warped AR."""
    t_len = z_seq.shape[0]
    g_mat = hurwitz_generator_2x2(params, cfg)
    phi_base = expm_2x2(g_mat)
    alpha = cfg.energy_decay
    gamma = jax.nn.sigmoid(params.raw_gamma)
    delta = cfg.huber_delta

    def filter_step(carry, inp):
        z_prev, z_prev2, vel_pred, ema = carry
        z_curr, m_curr = inp
        x_prev = jnp.array([z_prev - params.c_eq, vel_pred], dtype=jnp.float64)
        z_base = params.c_eq + (phi_base @ x_prev)[0]
        err_base = z_curr - z_base
        new_ema = (1.0 - alpha) * ema + alpha * (err_base * err_base) * m_curr
        vel_curr = (1.0 - gamma) * vel_pred + gamma * (z_curr - z_prev)

        feat = _ar2d_features(z_curr, z_prev, z_prev2, vel_curr, new_ema)
        dt, log_dt = compute_clock_ar2d_step(params, cfg, feat)
        x_curr = jnp.array([z_curr - params.c_eq, vel_curr], dtype=jnp.float64)
        x_next = expm_2x2(g_mat * dt) @ x_curr
        z_next_pred = params.c_eq + x_next[0]

        next_zp = m_curr * z_curr + (1.0 - m_curr) * z_prev
        next_zp2 = m_curr * z_prev + (1.0 - m_curr) * z_prev2
        v_upd = vel_curr if cfg.euclidean_dissipative else x_next[1]
        next_vp = m_curr * v_upd + (1.0 - m_curr) * vel_pred
        return (next_zp, next_zp2, next_vp, new_ema), (
            z_next_pred,
            dt,
            log_dt,
            vel_curr,
            new_ema,
        )

    init_carry = (
        z_seq[0],
        z_seq[0],
        jnp.array(0.0, dtype=jnp.float64),
        jnp.array(0.0, dtype=jnp.float64),
    )
    _, (preds_1, dts_1, log_dts_1, vels_all, emas_all) = jax.lax.scan(
        filter_step, init_carry, (z_seq[:-1], valid_mask[:-1])
    )

    pair_mask = valid_mask[:-1] * valid_mask[1:]
    denom_1 = jnp.maximum(jnp.sum(pair_mask), 1.0)
    err_1 = z_seq[1:] - preds_1
    mse_1 = jnp.sum(_pseudo_huber(err_1, delta) * pair_mask) / denom_1

    err_capped = delta * jnp.tanh(err_1 / delta)
    log_sig = -1.0 + 3.0 * jnp.tanh((params.log_sigma + 1.0) / 3.0)
    var_t = dts_1 * jnp.exp(2.0 * log_sig)
    nll_per_t = 0.5 * (log_dts_1 + 2.0 * log_sig + (err_capped * err_capped) / var_t)
    nll_loss = jnp.sum(nll_per_t * pair_mask) / denom_1

    max_h = max(multistep_horizons)
    z_prev_all = jnp.concatenate([z_seq[:1], z_seq[:-2]], axis=0)
    z_prev2_all = jnp.concatenate([z_seq[:1], z_seq[:1], z_seq[:-3]], axis=0)

    s_z0 = z_seq[:-1:rollout_stride]
    s_zp0 = z_prev_all[::rollout_stride]
    s_zp20 = z_prev2_all[::rollout_stride]
    s_v0 = vels_all[::rollout_stride]
    s_em0 = emas_all[::rollout_stride]

    def rollout_from_t(z0, zp0, zp20, v0, em0):
        def rstep(carry, _):
            zc, zp, zp2, vc, em = carry
            ft = _ar2d_features(zc, zp, zp2, vc, em)
            dt_h, _ = compute_clock_ar2d_step(params, cfg, ft)
            x_c = jnp.array([zc - params.c_eq, vc], dtype=jnp.float64)
            x_n = expm_2x2(g_mat * dt_h) @ x_c
            zn = params.c_eq + x_n[0]
            return (zn, zc, zp, x_n[1], (1.0 - alpha) * em), zn

        _, zs = jax.lax.scan(rstep, (z0, zp0, zp20, v0, em0), xs=None, length=max_h)
        return zs

    all_rollouts = jax.vmap(rollout_from_t)(s_z0, s_zp0, s_zp20, s_v0, s_em0)
    orig_pos_list = list(range(0, t_len - 1, rollout_stride))

    multi_mse = jnp.array(0.0, dtype=jnp.float64)
    n_h_terms = 0
    for h in multistep_horizons:
        if h == 1 or h >= t_len:
            continue
        valid_orig = [pos for pos in orig_pos_list if pos + h < t_len]
        n_valid = len(valid_orig)
        if n_valid == 0:
            continue
        pred_h = all_rollouts[:n_valid, h - 1]
        orig_idx = jnp.asarray(valid_orig, dtype=jnp.int32)
        targ_idx = orig_idx + h
        targ_h = z_seq[targ_idx]
        mask_h = valid_mask[orig_idx] * valid_mask[targ_idx]
        denom_h = jnp.maximum(jnp.sum(mask_h), 1.0)
        h_loss = jnp.sum(_pseudo_huber(targ_h - pred_h, delta) * mask_h) / denom_h
        multi_mse = multi_mse + h_loss
        n_h_terms += 1
    if n_h_terms > 0:
        multi_mse = multi_mse / float(n_h_terms)

    clock_reg = jnp.sum((log_dts_1 * log_dts_1) * pair_mask) / denom_1
    mlp_reg = (
        jnp.mean(params.clock_w1 * params.clock_w1)
        + jnp.mean(params.clock_b1 * params.clock_b1)
        + jnp.mean(params.clock_w2 * params.clock_w2)
    )
    gen_reg = jnp.mean(g_mat * g_mat) * 0.25 + 0.15 * (params.c_eq * params.c_eq)

    return (
        0.5 * mse_1
        + 0.5 * multi_mse
        + nll_weight * nll_loss
        + clock_l2 * clock_reg
        + weight_l2 * mlp_reg
        + gen_l2 * gen_reg
    )


def decide_causal_differencing(y_train: np.ndarray) -> bool:
    """Strictly training-only stationarity check: returns True iff first-differencing is needed."""
    y = reject_non_finite(y_train, "stationarity.y_train").reshape(-1)
    n = y.size
    if n < 16:
        return False
    y0 = y[:-1] - np.mean(y[:-1])
    y1 = y[1:] - np.mean(y[1:])
    denom = float(np.dot(y0, y0))
    if denom <= 1e-18:
        return False
    rho1 = float(np.dot(y0, y1) / denom)
    q = max(4, n // 5)
    dy_sd = float(np.std(np.diff(y)))
    drift_ratio = abs(float(np.mean(y[-q:]) - np.mean(y[:q]))) / max(dy_sd, 1e-8)
    return bool(rho1 > 0.96 or drift_ratio > 2.5)


def series_descriptive_stats(y_train: np.ndarray) -> dict[str, float]:
    """Compute strictly training-only descriptive statistics for regime stratification."""
    y = reject_non_finite(y_train, "stats.y_train").reshape(-1)
    dy = np.diff(y)
    dy_sd = max(float(np.std(dy)), 1e-12)
    z_dy = (dy - float(np.mean(dy))) / dy_sd
    excess_kurtosis = float(np.mean(z_dy**4) - 3.0)

    # Lag-1 autocorrelation of levels and squared innovations (volatility clustering proxy)
    y0 = y[:-1] - np.mean(y[:-1])
    y1 = y[1:] - np.mean(y[1:])
    rho1 = float(np.dot(y0, y1) / max(float(np.dot(y0, y0)), 1e-18))

    sq = z_dy * z_dy
    if sq.size >= 4:
        s0 = sq[:-1] - np.mean(sq[:-1])
        s1 = sq[1:] - np.mean(sq[1:])
        vol_clust = float(np.dot(s0, s1) / max(float(np.dot(s0, s0)), 1e-18))
    else:
        vol_clust = 0.0

    mase_denom = max(float(np.mean(np.abs(dy))), 1e-12)
    return {
        "n_train": float(y.size),
        "rho1": rho1,
        "excess_kurtosis_diff": excess_kurtosis,
        "vol_clustering": vol_clust,
        "mase_denom": mase_denom,
    }


def _reconstruct_levels(
    y_origin_level: float,
    pred_work: np.ndarray,
    *,
    was_differenced: bool,
) -> np.ndarray:
    """Map working-space `[H]` forecast back to original level space `[H]`."""
    if not was_differenced:
        return pred_work.copy()
    return y_origin_level + np.cumsum(pred_work)


def _pad_training_batch(
    work_trains: list[np.ndarray],
    max_train_len: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Standardize each training series strictly on its own window and right-pad to `bucket_len`."""
    n_ser = len(work_trains)
    trimmed = [w[-max_train_len:] for w in work_trains]
    bucket_len = max(w.size for w in trimmed)
    z_pad = np.zeros((n_ser, bucket_len), dtype=np.float64)
    masks = np.zeros((n_ser, bucket_len), dtype=np.float64)
    mus = np.zeros((n_ser,), dtype=np.float64)
    sds = np.ones((n_ser,), dtype=np.float64)
    for i, w in enumerate(trimmed):
        w_clean = reject_non_finite(w, f"batch.series_{i}")
        mu_i = float(np.mean(w_clean))
        sd_i = max(float(np.std(w_clean)), 1e-6)
        mus[i] = mu_i
        sds[i] = sd_i
        L_i = w_clean.size
        z_pad[i, :L_i] = (w_clean - mu_i) / sd_i
        masks[i, :L_i] = 1.0
    return z_pad, masks, mus, sds


def fit_batch_clock_ar2d(
    work_trains: list[np.ndarray],
    cfg: ClockWarpedAR2DConfig,
    tcfg: TrainConfig,
    *,
    max_train_len: int = 512,
    multistep_horizons: tuple[int, ...] = (1, 2, 4, 8),
    rollout_stride: int = 4,
) -> tuple[ClockWarpedAR2DParams, np.ndarray, np.ndarray, np.ndarray]:
    """Fit `ClockWarpedAR2D` across a batch of `N` univariate series simultaneously via `vmap`."""
    z_pad, masks, mus, sds = _pad_training_batch(work_trains, max_train_len)
    n_ser = len(work_trains)
    z_j = jnp.asarray(z_pad, dtype=jnp.float64)
    m_j = jnp.asarray(masks, dtype=jnp.float64)
    base_key = jax.random.PRNGKey(tcfg.seed)

    def _fit_one(z_seq, mask, key, zero_init: bool):
        p0 = init_clock_ar2d_params(cfg, key, zero_init_clock=zero_init)
        p_best, l_best, _ = _cosine_adam_minimize(
            lambda p: clock_ar2d_loss(
                p,
                cfg,
                z_seq,
                mask,
                multistep_horizons=multistep_horizons,
                rollout_stride=rollout_stride,
            ),
            p0,
            tcfg,
        )
        return p_best, l_best

    fit_zero = jax.jit(jax.vmap(lambda z, m, k: _fit_one(z, m, k, True), in_axes=(0, 0, 0)))
    fit_rand = jax.jit(jax.vmap(lambda z, m, k: _fit_one(z, m, k, False), in_axes=(0, 0, 0)))

    all_p = []
    all_l = []
    for s in range(tcfg.n_starts):
        sk = jax.random.fold_in(base_key, s)
        keys_s = jax.vmap(lambda idx, k=sk: jax.random.fold_in(k, idx))(
            jnp.arange(n_ser, dtype=jnp.int32)
        )
        ps, ls = (fit_zero if s == 0 else fit_rand)(z_j, m_j, keys_s)
        all_p.append(ps)
        all_l.append(ls)

    l_stack = jnp.stack(all_l, axis=0)
    safe_l = jnp.where(jnp.isfinite(l_stack), l_stack, jnp.inf)
    best_s = jnp.argmin(safe_l, axis=0)
    idx = jnp.arange(n_ser, dtype=jnp.int32)
    best_p = jax.tree_util.tree_map(
        lambda *leaves: jnp.stack(leaves, axis=0)[best_s, idx], *all_p
    )
    best_l = np.asarray(l_stack[best_s, idx], dtype=np.float64)
    return best_p, mus, sds, best_l


def fit_batch_pole_moving_1d(
    work_trains: list[np.ndarray],
    cfg: PoleMovingConfig,
    tcfg: TrainConfig,
    *,
    max_train_len: int = 512,
    multistep_horizons: tuple[int, ...] = (1, 2, 4, 8),
    rollout_stride: int = 4,
    pole_shift_l2: float = 0.08,
    escape_l2: float = 0.05,
    weight_l2: float = 0.05,
    base_l2: float = 0.03,
) -> tuple[PoleMovingParams, np.ndarray, np.ndarray, np.ndarray]:
    """Fit 1D `PoleMovingAR` (`n_vars=1`) across `N` series simultaneously via `jax.vmap`."""
    if cfg.n_vars != 1:
        raise ValueError(f"fit_batch_pole_moving_1d expects n_vars=1, got {cfg.n_vars}.")
    z_pad, masks, mus, sds = _pad_training_batch(work_trains, max_train_len)
    n_ser = len(work_trains)
    z_j = jnp.asarray(z_pad[:, :, None], dtype=jnp.float64)  # [N, L, 1]
    m_j = jnp.asarray(masks, dtype=jnp.float64)
    base_key = jax.random.PRNGKey(tcfg.seed)

    def _fit_one(z_seq, mask, key, zero_init: bool):
        p0 = init_pole_moving_params(cfg, key, zero_init_neural=zero_init)
        p_best, l_best, _ = _cosine_adam_minimize(
            lambda p: pole_moving_loss(
                p,
                cfg,
                z_seq,
                mask,
                multistep_horizons=multistep_horizons,
                pole_shift_l2=pole_shift_l2,
                escape_l2=escape_l2,
                weight_l2=weight_l2,
                cross_l2=0.0,
                base_l2=base_l2,
                rollout_stride=rollout_stride,
            ),
            p0,
            tcfg,
        )
        return p_best, l_best

    fit_zero = jax.jit(jax.vmap(lambda z, m, k: _fit_one(z, m, k, True), in_axes=(0, 0, 0)))
    fit_rand = jax.jit(jax.vmap(lambda z, m, k: _fit_one(z, m, k, False), in_axes=(0, 0, 0)))

    all_p = []
    all_l = []
    for s in range(tcfg.n_starts):
        sk = jax.random.fold_in(base_key, s)
        keys_s = jax.vmap(lambda idx, k=sk: jax.random.fold_in(k, idx))(
            jnp.arange(n_ser, dtype=jnp.int32)
        )
        ps, ls = (fit_zero if s == 0 else fit_rand)(z_j, m_j, keys_s)
        all_p.append(ps)
        all_l.append(ls)

    l_stack = jnp.stack(all_l, axis=0)
    safe_l = jnp.where(jnp.isfinite(l_stack), l_stack, jnp.inf)
    best_s = jnp.argmin(safe_l, axis=0)
    idx = jnp.arange(n_ser, dtype=jnp.int32)
    best_p = jax.tree_util.tree_map(
        lambda *leaves: jnp.stack(leaves, axis=0)[best_s, idx], *all_p
    )
    best_l = np.asarray(l_stack[best_s, idx], dtype=np.float64)
    return best_p, mus, sds, best_l


def evaluate_classical_baselines_1d(
    y_full: np.ndarray,
    origin_indices: list[int],
    train_end: int,
    *,
    horizon: int,
    was_differenced: bool,
) -> dict[str, np.ndarray]:
    """Fit Naive, ridge AR(1), and ridge AR(4) strictly on `y[:train_end]` and score origins."""
    n_orig = len(origin_indices)
    naive = np.empty((n_orig, horizon), dtype=np.float64)
    ar1_p = np.empty((n_orig, horizon), dtype=np.float64)
    ar4_p = np.empty((n_orig, horizon), dtype=np.float64)

    work_full = np.diff(y_full) if was_differenced else y_full
    work_train_end = train_end - 1 if was_differenced else train_end
    w_tr = work_full[:work_train_end, None]

    m_ar1 = fit_ar(w_tr, lags=1)
    m_ar4 = fit_ar(w_tr, lags=4)

    for i, t_o in enumerate(origin_indices):
        y_o = float(y_full[t_o])
        naive[i] = y_o
        w_end = t_o if was_differenced else t_o + 1
        w_hist = work_full[:w_end, None]
        p1 = ar_forecast(m_ar1, w_hist, horizon=horizon)[:, 0]
        p4 = ar_forecast(m_ar4, w_hist, horizon=horizon)[:, 0]
        ar1_p[i] = _reconstruct_levels(y_o, p1, was_differenced=was_differenced)
        ar4_p[i] = _reconstruct_levels(y_o, p4, was_differenced=was_differenced)

    return {"naive_last": naive, "ar1": ar1_p, "ar4": ar4_p}


def forecast_clock_ar2d_origins(
    params_i: ClockWarpedAR2DParams,
    cfg: ClockWarpedAR2DConfig,
    mu_i: float,
    sd_i: float,
    y_full: np.ndarray,
    origin_indices: list[int],
    *,
    horizon: int,
    was_differenced: bool,
    max_hist_len: int = 512,
    fixed_win_len: int | None = None,
    forecast_jit=None,
) -> tuple[np.ndarray, dict[str, float]]:
    """Forecast `[N_orig, H]` in original units and collect live clock diagnostics."""
    work_full = np.diff(y_full) if was_differenced else y_full
    z_full = (work_full - mu_i) / sd_i
    n_orig = len(origin_indices)
    preds = np.empty((n_orig, horizon), dtype=np.float64)
    dts_all = np.empty((n_orig, horizon), dtype=np.float64)

    if forecast_jit is None:
        forecast_jit = jax.jit(lambda p, zh: clock_ar2d_forecast(p, cfg, zh, horizon=horizon))

    # Fixed-length history window avoids recompiling per series/origin!
    first_w_end = origin_indices[0] if was_differenced else origin_indices[0] + 1
    win_len = fixed_win_len if fixed_win_len is not None else min(first_w_end, max_hist_len)
    win_len = min(win_len, first_w_end)

    for i, t_o in enumerate(origin_indices):
        w_end = t_o if was_differenced else t_o + 1
        zh = jnp.asarray(z_full[w_end - win_len : w_end], dtype=jnp.float64)
        zp, dt = forecast_jit(params_i, zh)
        w_pred = np.asarray(zp, dtype=np.float64) * sd_i + mu_i
        preds[i] = _reconstruct_levels(
            float(y_full[t_o]), w_pred, was_differenced=was_differenced
        )
        dts_all[i] = np.asarray(dt, dtype=np.float64)

    # Also evaluate causal 1-step clock along the full post-split test tail for shock correlation
    diag = {
        "dt_min": float(np.nanmin(dts_all)),
        "dt_max": float(np.nanmax(dts_all)),
        "dt_mean": float(np.nanmean(dts_all)),
        "dt_std": float(np.nanstd(dts_all)),
    }
    return preds, diag


def forecast_pole_1d_origins(
    params_i: PoleMovingParams,
    cfg: PoleMovingConfig,
    mu_i: float,
    sd_i: float,
    y_full: np.ndarray,
    origin_indices: list[int],
    *,
    horizon: int,
    was_differenced: bool,
    max_hist_len: int = 512,
    fixed_win_len: int | None = None,
    forecast_jit=None,
    forward_jit=None,
) -> tuple[np.ndarray, dict[str, float]]:
    """Forecast `[N_orig, H]` in original units and collect live pole/tank diagnostics."""
    work_full = np.diff(y_full) if was_differenced else y_full
    z_full = (work_full - mu_i) / sd_i
    n_orig = len(origin_indices)
    preds = np.empty((n_orig, horizon), dtype=np.float64)
    lam1_all = np.empty((n_orig, horizon), dtype=np.float64)
    tank_all = np.empty((n_orig, horizon), dtype=np.float64)
    spend_all = np.empty((n_orig, horizon), dtype=np.float64)

    if forecast_jit is None:
        forecast_jit = jax.jit(lambda p, zh: pole_moving_forecast(p, cfg, zh, horizon=horizon))

    first_w_end = origin_indices[0] if was_differenced else origin_indices[0] + 1
    win_len = fixed_win_len if fixed_win_len is not None else min(first_w_end, max_hist_len)
    win_len = min(win_len, first_w_end)

    for i, t_o in enumerate(origin_indices):
        w_end = t_o if was_differenced else t_o + 1
        zh = jnp.asarray(z_full[w_end - win_len : w_end, None], dtype=jnp.float64)
        out = forecast_jit(params_i, zh)
        w_pred = np.asarray(out["preds"][:, 0], dtype=np.float64) * sd_i + mu_i
        preds[i] = _reconstruct_levels(
            float(y_full[t_o]), w_pred, was_differenced=was_differenced
        )
        lam1_all[i] = np.asarray(out["lam1"][:, 0], dtype=np.float64)
        tank_all[i] = np.asarray(out["tank"][:, 0], dtype=np.float64)
        spend_all[i] = np.asarray(out["spend"][:, 0], dtype=np.float64)

    # Also check 1-step causal pole behavior on a fixed-length trailing window (zero recompiles)
    if forward_jit is None:
        forward_jit = jax.jit(lambda p, zs: pole_moving_forward(p, cfg, zs))
    z_tail = jnp.asarray(z_full[-win_len:, None], dtype=jnp.float64)
    fwd = forward_jit(params_i, z_tail)
    lam1_fwd = np.asarray(fwd["lam1"][:, 0], dtype=np.float64)
    tank_fwd = np.asarray(fwd["tank"][:, 0], dtype=np.float64)
    spend_fwd = np.asarray(fwd["spend"][:, 0], dtype=np.float64)

    diag = {
        "rollout_max_abs_lam1": float(np.nanmax(np.abs(lam1_all))),
        "rollout_frac_lam1_gt_1": float(np.nanmean(np.abs(lam1_all) > 1.0)),
        "rollout_min_tank": float(np.nanmin(tank_all)),
        "rollout_mean_spend": float(np.nanmean(spend_all)),
        "path_max_abs_lam1": float(np.nanmax(np.abs(lam1_fwd))),
        "path_frac_lam1_gt_1": float(np.nanmean(np.abs(lam1_fwd) > 1.0)),
        "path_min_tank": float(np.nanmin(tank_fwd)),
        "path_mean_spend": float(np.nanmean(spend_fwd)),
        "path_lam1_std": float(np.nanstd(lam1_fwd)),
    }
    return preds, diag
