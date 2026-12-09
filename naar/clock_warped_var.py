"""Idea 1: Clock-Warped Vector Autoregression (ClockWarpedVAR v2) in float64 JAX.

Keeps a single constant, globally Hurwitz-stable continuous-time linear generator
`G = -c * (R + J) Q` (where `R = M M^T + eps_r I`, `J = W - W^T`, `Q = L L^T + eps_q I`),
and lets a small strictly causal neural network control the internal economic clock
increment `dt_t = exp(max_log_dt * tanh(mlp(feat_t))) > 0`.

v2 structural refinements (diagnosed from v1):
- Bounded `tanh(z / 3)` causal features prevent `-10 sigma` shock extrapolation.
- Parsimonious clock network (`hidden_dim = 6`, `max_log_dt = 0.65`, `dt in [0.52, 1.92]`)
  with Minnesota-strength shrinkage avoids overfitting 40-60 quarter panels.
- Smooth pseudo-Huber residual loss (`delta = 2.5`) prevents single extreme outliers
  (e.g. mandatory lockdowns) from hijacking the linear generator `G`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax.scipy.linalg import expm

jax.config.update("jax_enable_x64", True)


@dataclass(frozen=True)
class ClockWarpedConfig:
    """Static architecture and stability settings for ClockWarpedVAR."""

    n_vars: int = 5
    hidden_dim: int = 6
    clock_active: bool = True
    max_log_dt: float = 0.65  # dt in [exp(-0.65), exp(0.65)] ~= [0.522, 1.916]
    eps_r: float = 1e-3
    eps_q: float = 1e-2
    max_gen_norm: float = 12.0  # Smooth Frobenius cap prevents Padé expm overflow
    energy_decay: float = 0.35  # EMA rate for strictly causal surprise energy
    huber_delta: float = 2.5  # Smooth pseudo-Huber outlier robustness scale
    prior_diag_decay: tuple[float, ...] = (1.35, 1.35, 0.95, 0.12, 0.12)


class ClockWarpedParams(NamedTuple):
    """Differentiable parameter PyTree for ClockWarpedVAR."""

    m_mat: jnp.ndarray  # [K, K] dissipation Cholesky factor
    w_mat: jnp.ndarray  # [K, K] skew-symmetric oscillatory factor
    l_mat: jnp.ndarray  # [K, K] Lyapunov metric Cholesky factor
    c_eq: jnp.ndarray  # [K] standardized equilibrium mean
    log_sigma: jnp.ndarray  # [K] base innovation log-std (subordinated OU)
    clock_w1: jnp.ndarray  # [2*K + 2, H]
    clock_b1: jnp.ndarray  # [H]
    clock_w2: jnp.ndarray  # [H] (zero bias breaks G <-> dt gauge)


def init_clock_warped_params(
    cfg: ClockWarpedConfig,
    key: jax.Array,
    *,
    zero_init_clock: bool = True,
) -> ClockWarpedParams:
    """Initialize Hurwitz-stable linear backbone plus zero-nested neural clock."""
    k = cfg.n_vars
    h = cfg.hidden_dim
    k1, k2 = jax.random.split(key)

    if len(cfg.prior_diag_decay) == k:
        decays = jnp.asarray(cfg.prior_diag_decay, dtype=jnp.float64)
    else:
        decays = jnp.full((k,), 0.60, dtype=jnp.float64)

    m_diag = jnp.sqrt(jnp.maximum(decays - cfg.eps_r, 1e-4))
    m_mat = jnp.diag(m_diag)
    w_mat = jnp.zeros((k, k), dtype=jnp.float64)
    l_mat = jnp.eye(k, dtype=jnp.float64)
    c_eq = jnp.zeros((k,), dtype=jnp.float64)
    log_sigma = jnp.full((k,), -0.2, dtype=jnp.float64)

    feat_dim = 2 * k + 2
    scale_w1 = 0.20 / jnp.sqrt(float(feat_dim))
    clock_w1 = jax.random.normal(k1, (feat_dim, h), dtype=jnp.float64) * scale_w1
    clock_b1 = jnp.zeros((h,), dtype=jnp.float64)
    if zero_init_clock:
        clock_w2 = jnp.zeros((h,), dtype=jnp.float64)
    else:
        clock_w2 = jax.random.normal(k2, (h,), dtype=jnp.float64) * 0.04

    return ClockWarpedParams(
        m_mat=m_mat,
        w_mat=w_mat,
        l_mat=l_mat,
        c_eq=c_eq,
        log_sigma=log_sigma,
        clock_w1=clock_w1,
        clock_b1=clock_b1,
        clock_w2=clock_w2,
    )


def hurwitz_generator(params: ClockWarpedParams, cfg: ClockWarpedConfig) -> jnp.ndarray:
    """Build strictly Hurwitz-stable, norm-bounded generator `G = -c * (R + J) Q`."""
    k = cfg.n_vars
    eye = jnp.eye(k, dtype=jnp.float64)
    r_mat = params.m_mat @ params.m_mat.T + cfg.eps_r * eye
    j_mat = params.w_mat - params.w_mat.T
    q_mat = params.l_mat @ params.l_mat.T + cfg.eps_q * eye
    g_raw = -(r_mat + j_mat) @ q_mat
    frob_sq = jnp.sum(g_raw * g_raw)
    c_max = cfg.max_gen_norm
    scale = c_max / jnp.sqrt(c_max * c_max + frob_sq)
    return g_raw * scale


def _causal_features(
    z_curr: jnp.ndarray,
    z_prev: jnp.ndarray,
    surprise_ema: jnp.ndarray,
) -> jnp.ndarray:
    """Strictly causal bounded state features `[2*K + 2]` safe under extreme shocks."""
    z_b = jnp.tanh(z_curr / 3.0)
    dz_b = jnp.tanh((z_curr - z_prev) / 3.0)
    state_energy = jnp.log1p(jnp.mean(z_b * z_b))
    shock_energy = jnp.log1p(jnp.tanh(surprise_ema / 4.0) * 4.0)
    return jnp.concatenate([z_b, dz_b, jnp.array([state_energy, shock_energy], dtype=jnp.float64)])


def _pseudo_huber(err: jnp.ndarray, delta: float) -> jnp.ndarray:
    """Smooth C-infinity pseudo-Huber loss equal to ~0.5*e^2 near zero and linear in tails."""
    r = err / delta
    return 2.0 * (delta * delta) * (jnp.sqrt(1.0 + r * r) - 1.0)


def compute_clock_step(
    params: ClockWarpedParams,
    cfg: ClockWarpedConfig,
    feat: jnp.ndarray,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Return `(dt_t, log_dt_t)` strictly positive and bounded; exact `(1.0, 0.0)` when off."""
    if not cfg.clock_active:
        zero = jnp.array(0.0, dtype=jnp.float64)
        return jnp.array(1.0, dtype=jnp.float64), zero
    hidden = jnp.tanh(feat @ params.clock_w1 + params.clock_b1)
    raw = jnp.dot(hidden, params.clock_w2)
    log_dt = cfg.max_log_dt * jnp.tanh(raw)
    return jnp.exp(log_dt), log_dt


def clock_warped_forward(
    params: ClockWarpedParams,
    cfg: ClockWarpedConfig,
    z_seq: jnp.ndarray,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Run strictly causal 1-step-ahead predictions along standardized sequence `z_seq [T, K]`."""
    g_mat = hurwitz_generator(params, cfg)
    phi_base = expm(g_mat)
    alpha = cfg.energy_decay

    def step_fn(carry: tuple[jnp.ndarray, jnp.ndarray], z_curr: jnp.ndarray):
        z_prev, surprise_ema = carry
        z_base_pred = params.c_eq + phi_base @ (z_prev - params.c_eq)
        err_base = z_curr - z_base_pred
        sq_energy = jnp.mean(err_base * err_base)
        new_ema = (1.0 - alpha) * surprise_ema + alpha * sq_energy

        feat = _causal_features(z_curr, z_prev, new_ema)
        dt, log_dt = compute_clock_step(params, cfg, feat)
        phi_t = expm(g_mat * dt)
        z_next_pred = params.c_eq + phi_t @ (z_curr - params.c_eq)
        return (z_curr, new_ema), (z_next_pred, dt, log_dt)

    init_carry = (z_seq[0], jnp.array(0.0, dtype=jnp.float64))
    _, (preds, dts, log_dts) = jax.lax.scan(step_fn, init_carry, z_seq[:-1])
    return preds, dts, log_dts


def clock_warped_forecast(
    params: ClockWarpedParams,
    cfg: ClockWarpedConfig,
    z_hist: jnp.ndarray,
    *,
    horizon: int = 8,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Iteratively forecast `horizon` steps ahead from standardized history `z_hist [T_h, K]`."""
    g_mat = hurwitz_generator(params, cfg)
    phi_base = expm(g_mat)
    alpha = cfg.energy_decay

    def filter_fn(carry: tuple[jnp.ndarray, jnp.ndarray], z_curr: jnp.ndarray):
        z_prev, ema = carry
        z_base = params.c_eq + phi_base @ (z_prev - params.c_eq)
        err = z_curr - z_base
        new_ema = (1.0 - alpha) * ema + alpha * jnp.mean(err * err)
        return (z_curr, new_ema), None

    init_filter = (z_hist[0], jnp.array(0.0, dtype=jnp.float64))
    (last_z, last_ema), _ = jax.lax.scan(filter_fn, init_filter, z_hist)
    prev_z = z_hist[-2] if z_hist.shape[0] >= 2 else z_hist[-1]

    def rollout_fn(carry: tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray], _):
        z_curr, z_prev, ema = carry
        feat = _causal_features(z_curr, z_prev, ema)
        dt, _ = compute_clock_step(params, cfg, feat)
        z_next = params.c_eq + expm(g_mat * dt) @ (z_curr - params.c_eq)
        next_ema = (1.0 - alpha) * ema
        return (z_next, z_curr, next_ema), (z_next, dt)

    _, (z_preds, future_dts) = jax.lax.scan(
        rollout_fn,
        (last_z, prev_z, last_ema),
        xs=None,
        length=horizon,
    )
    return z_preds, future_dts


def clock_warped_loss(
    params: ClockWarpedParams,
    cfg: ClockWarpedConfig,
    z_seq: jnp.ndarray,
    valid_mask: jnp.ndarray,
    *,
    multistep_horizons: tuple[int, ...] = (1, 2, 4, 8),
    nll_weight: float = 0.15,
    clock_l2: float = 0.18,
    weight_l2: float = 0.12,
    gen_l2: float = 0.10,
    rollout_stride: int = 2,
) -> jnp.ndarray:
    """Strictly masked multi-step Huber + subordinated OU NLL loss with Minnesota shrinkage."""
    t_len = z_seq.shape[0]
    g_mat = hurwitz_generator(params, cfg)
    phi_base = expm(g_mat)
    alpha = cfg.energy_decay
    delta = cfg.huber_delta

    def filter_step(
        carry: tuple[jnp.ndarray, jnp.ndarray],
        inputs: tuple[jnp.ndarray, jnp.ndarray],
    ):
        z_prev, ema = carry
        z_curr, m_curr = inputs
        z_base = params.c_eq + phi_base @ (z_prev - params.c_eq)
        err = z_curr - z_base
        sq_e = jnp.mean(err * err)
        new_ema = (1.0 - alpha) * ema + alpha * sq_e * m_curr
        feat = _causal_features(z_curr, z_prev, new_ema)
        dt, log_dt = compute_clock_step(params, cfg, feat)
        z_next_pred = params.c_eq + expm(g_mat * dt) @ (z_curr - params.c_eq)
        return (z_curr * m_curr + z_prev * (1.0 - m_curr), new_ema), (
            z_next_pred,
            dt,
            log_dt,
            new_ema,
        )

    init_carry = (z_seq[0], jnp.array(0.0, dtype=jnp.float64))
    _, (preds_1, dts_1, log_dts_1, emas_all) = jax.lax.scan(
        filter_step,
        init_carry,
        (z_seq[:-1], valid_mask[:-1]),
    )

    pair_mask = valid_mask[:-1] * valid_mask[1:]
    denom_1 = jnp.maximum(jnp.sum(pair_mask), 1.0)
    err_1 = z_seq[1:] - preds_1
    mse_1 = jnp.sum(jnp.mean(_pseudo_huber(err_1, delta), axis=-1) * pair_mask) / denom_1

    # Subordinated OU NLL on smoothly capped residuals so outliers do not hijack G or dt
    err_capped = delta * jnp.tanh(err_1 / delta)
    log_sig = -1.0 + 3.0 * jnp.tanh((params.log_sigma + 1.0) / 3.0)
    var_base = jnp.exp(2.0 * log_sig)[None, :]
    var_t = dts_1[:, None] * var_base
    nll_per_t = 0.5 * jnp.mean(
        log_dts_1[:, None] + 2.0 * log_sig[None, :] + (err_capped * err_capped) / var_t,
        axis=-1,
    )
    nll_loss = jnp.sum(nll_per_t * pair_mask) / denom_1

    # Strided multi-step autonomous rollout loss (cuts GPU expm work cleanly without losing info)
    max_h = max(multistep_horizons)
    z_prev_all = jnp.concatenate([z_seq[:1], z_seq[:-2]], axis=0)
    s_z0 = z_seq[:-1:rollout_stride]
    s_zp0 = z_prev_all[::rollout_stride]
    s_em0 = emas_all[::rollout_stride]

    def rollout_from_t(z0: jnp.ndarray, zp0: jnp.ndarray, ema0: jnp.ndarray) -> jnp.ndarray:
        def rstep(carry: tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray], _):
            zc, zp, em = carry
            ft = _causal_features(zc, zp, em)
            dt_h, _ = compute_clock_step(params, cfg, ft)
            zn = params.c_eq + expm(g_mat * dt_h) @ (zc - params.c_eq)
            return (zn, zc, (1.0 - alpha) * em), zn

        _, zs = jax.lax.scan(rstep, (z0, zp0, ema0), xs=None, length=max_h)
        return zs

    all_rollouts = jax.vmap(rollout_from_t)(s_z0, s_zp0, s_em0)  # [N_s, max_h, K]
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
        pred_h = all_rollouts[:n_valid, h - 1, :]
        orig_idx = jnp.asarray(valid_orig, dtype=jnp.int32)
        targ_idx = orig_idx + h
        targ_h = z_seq[targ_idx]
        mask_h = valid_mask[orig_idx] * valid_mask[targ_idx]
        denom_h = jnp.maximum(jnp.sum(mask_h), 1.0)
        err_h = targ_h - pred_h
        h_loss = jnp.sum(jnp.mean(_pseudo_huber(err_h, delta), axis=-1) * mask_h) / denom_h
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
    k = cfg.n_vars
    if len(cfg.prior_diag_decay) == k:
        target_g = -jnp.diag(jnp.asarray(cfg.prior_diag_decay, dtype=jnp.float64))
    else:
        target_g = -0.60 * jnp.eye(k, dtype=jnp.float64)
    off_mask = 1.0 - jnp.eye(k, dtype=jnp.float64)
    g_diff = g_mat - target_g
    gen_reg = jnp.mean((g_diff * g_diff) * (1.0 + 3.0 * off_mask)) + 0.15 * jnp.mean(
        params.c_eq * params.c_eq
    )

    return (
        0.5 * mse_1
        + 0.5 * multi_mse
        + nll_weight * nll_loss
        + clock_l2 * clock_reg
        + weight_l2 * mlp_reg
        + gen_l2 * gen_reg
    )
