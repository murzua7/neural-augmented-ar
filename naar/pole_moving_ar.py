"""Idea 2: Pole-Moving Schur-Stable Neural AR/VAR with Budgeted Bubble Escape (v2).

v2 structural upgrade (diagnosed from v1's COVID-shock transient blow-up and formally
verified in Lean 4):
1. Separated pole radii (`|lam1_stable| < 0.94`, `|lam2| < 0.40`, `r_c < 0.35`) prevent
   near-Jordan 4-root collisions where frozen-time Schur stability still yields huge
   1-step coefficient sums.
2. Smooth l1-row contraction on the coupled stable core (`row_l1_cap = 0.97`, order `p = 16`):
     `scale_j = (1 + (s_j / c)^16)^(-1/16)`
   guarantees `sum_k |phi_{j,k}(t)| + sum_{m != j} |B_{j,m}| < c < 1` at EVERY step
   and for EVERY variable row, establishing **Uniform Joint Spectral Radius Contraction**
   (`‖z_{t+1} - c_eq‖_∞ ≤ c * max_{k<=3} ‖z_{t-k} - c_eq‖_∞`) under arbitrary time-varying
   pole switching and arbitrary cross-variable coupling!
3. Budgeted bubble escape (`E_{t+1} = (1 - drain*u)*E + refill*(1 - u)^2*(E_max - E)`)
   applies a strictly tank-throttled temporary explosive boost on the dominant lag-1 mode
   (`|lam1| <= r_stable + max_excess = 1.08`), automatically snapping back inside the
   Lean-verified Joint Spectral Radius contraction as `E_t -> 0`.
4. Bounded `tanh(z / 3)` causal features, parsimonious `hidden_dim = 6`, and smooth
   pseudo-Huber loss (`delta = 2.5`) prevent overfitting on short macro panels.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)


@dataclass(frozen=True)
class PoleMovingConfig:
    """Static architecture, Joint Spectral Radius contraction, and bubble-budget settings."""

    n_vars: int = 5
    hidden_dim: int = 6
    neural_active: bool = True
    escape_active: bool = True
    cross_active: bool = True
    r_stable: float = 0.94
    r_secondary: float = 0.40  # Separated from r_stable to prevent Jordan blocks
    r_cycle: float = 0.35
    row_l1_cap: float = 0.97  # Uniform Joint Spectral Radius contraction cap (< 1)
    contract_rows: bool = True  # Set False ONLY for uncontracted frozen-time Schur ablation
    l1_smooth_eps: float = 1e-6
    max_pole_shift: float = 0.35
    max_omega_shift: float = 0.30
    max_excess: float = 0.14  # max |lam1| <= r_stable + max_excess = 1.08
    e_max: float = 1.0
    drain_rate: float = 0.45
    refill_rate: float = 0.15
    energy_decay: float = 0.35
    huber_delta: float = 2.5
    esc_bias_init: float = -4.0
    prior_lam1: tuple[float, ...] = (0.20, 0.20, 0.30, 0.86, 0.86)


class PoleMovingParams(NamedTuple):
    """Differentiable parameter PyTree for PoleMovingAR / PoleMovingVAR."""

    base_eta1: jnp.ndarray  # [K] dominant real pole (unconstrained)
    base_eta2: jnp.ndarray  # [K] secondary real pole (unconstrained)
    base_rc_raw: jnp.ndarray  # [K] complex pair radius logit
    base_omega_raw: jnp.ndarray  # [K] complex pair frequency logit
    c_eq: jnp.ndarray  # [K] standardized equilibrium mean
    cross_mat: jnp.ndarray  # [K, K] off-diagonal lag-1 coupling (diagonal zeroed)
    net_w1: jnp.ndarray  # [2*K + 2, H]
    net_b1: jnp.ndarray  # [H]
    net_w_pole: jnp.ndarray  # [H, 4*K] pole shifts (zero-initialized)
    net_w_esc: jnp.ndarray  # [H, K] bubble escape gate weights (zero-initialized)
    esc_bias: jnp.ndarray  # [K] escape bias (initialized negative so calm -> ~0)


def levinson_durbin_from_pacf(pacf: jnp.ndarray) -> jnp.ndarray:
    """Differentiable Levinson-Durbin map from reflection coefficients `r in (-1, 1)` to AR(p)."""
    p = pacf.shape[0]
    phi = jnp.zeros((p,), dtype=jnp.float64)
    for k in range(p):
        rk = pacf[k]
        if k == 0:
            phi = phi.at[0].set(rk)
        else:
            prev = phi[:k]
            updated = prev - rk * prev[::-1]
            phi = phi.at[:k].set(updated).at[k].set(rk)
    return phi


def poles_to_ar4_coeffs(
    lam1: jnp.ndarray,
    lam2: jnp.ndarray,
    r_c: jnp.ndarray,
    omega: jnp.ndarray,
) -> jnp.ndarray:
    """Map poles `(lam1, lam2, r_c * exp(+-i * omega))` to AR(4) `[phi1, phi2, phi3, phi4]`."""
    a1 = lam1 + lam2
    a2 = lam1 * lam2
    b1 = 2.0 * r_c * jnp.cos(omega)
    b2 = r_c * r_c
    phi1 = a1 + b1
    phi2 = -(a2 + b2 + a1 * b1)
    phi3 = a1 * b2 + a2 * b1
    phi4 = -a2 * b2
    return jnp.stack([phi1, phi2, phi3, phi4], axis=-1)


def init_pole_moving_params(
    cfg: PoleMovingConfig,
    key: jax.Array,
    *,
    zero_init_neural: bool = True,
) -> PoleMovingParams:
    """Initialize Schur-stable base poles plus zero-nested neural pole controller."""
    k = cfg.n_vars
    h = cfg.hidden_dim
    k1, k2, k3 = jax.random.split(key, 3)

    if len(cfg.prior_lam1) == k:
        l1_init = jnp.asarray(cfg.prior_lam1, dtype=jnp.float64)
    else:
        l1_init = jnp.full((k,), 0.40, dtype=jnp.float64)

    ratio = jnp.clip(l1_init / cfg.r_stable, -0.95, 0.95)
    base_eta1 = jnp.arctanh(ratio)
    base_eta2 = jnp.zeros((k,), dtype=jnp.float64)
    base_rc_raw = jnp.full((k,), -2.2, dtype=jnp.float64)
    base_omega_raw = jnp.full((k,), -1.1, dtype=jnp.float64)
    c_eq = jnp.zeros((k,), dtype=jnp.float64)
    cross_mat = jnp.zeros((k, k), dtype=jnp.float64)

    feat_dim = 2 * k + 2
    scale_w1 = 0.20 / jnp.sqrt(float(feat_dim))
    net_w1 = jax.random.normal(k1, (feat_dim, h), dtype=jnp.float64) * scale_w1
    net_b1 = jnp.zeros((h,), dtype=jnp.float64)
    if zero_init_neural:
        net_w_pole = jnp.zeros((h, 4 * k), dtype=jnp.float64)
        net_w_esc = jnp.zeros((h, k), dtype=jnp.float64)
    else:
        net_w_pole = jax.random.normal(k2, (h, 4 * k), dtype=jnp.float64) * 0.04
        net_w_esc = jax.random.normal(k3, (h, k), dtype=jnp.float64) * 0.04
    esc_bias = jnp.full((k,), cfg.esc_bias_init, dtype=jnp.float64)

    return PoleMovingParams(
        base_eta1=base_eta1,
        base_eta2=base_eta2,
        base_rc_raw=base_rc_raw,
        base_omega_raw=base_omega_raw,
        c_eq=c_eq,
        cross_mat=cross_mat,
        net_w1=net_w1,
        net_b1=net_b1,
        net_w_pole=net_w_pole,
        net_w_esc=net_w_esc,
        esc_bias=esc_bias,
    )


def _causal_features(
    z_curr: jnp.ndarray,
    z_prev: jnp.ndarray,
    surprise_ema: jnp.ndarray,
) -> jnp.ndarray:
    z_b = jnp.tanh(z_curr / 3.0)
    dz_b = jnp.tanh((z_curr - z_prev) / 3.0)
    state_e = jnp.log1p(jnp.mean(z_b * z_b))
    shock_e = jnp.log1p(jnp.tanh(surprise_ema / 4.0) * 4.0)
    return jnp.concatenate([z_b, dz_b, jnp.array([state_e, shock_e], dtype=jnp.float64)])


def _pseudo_huber(err: jnp.ndarray, delta: float) -> jnp.ndarray:
    r = err / delta
    return 2.0 * (delta * delta) * (jnp.sqrt(1.0 + r * r) - 1.0)


def _masked_cross_matrix(params: PoleMovingParams, cfg: PoleMovingConfig) -> jnp.ndarray:
    if not cfg.cross_active:
        return jnp.zeros((cfg.n_vars, cfg.n_vars), dtype=jnp.float64)
    eye = jnp.eye(cfg.n_vars, dtype=jnp.float64)
    return 0.25 * jnp.tanh(params.cross_mat) * (1.0 - eye)


def contract_coupled_rows(
    phis_stable: jnp.ndarray,
    cross_mat: jnp.ndarray,
    cfg: PoleMovingConfig,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Smoothly contract each variable's stable row so `sum|phi_k| + sum|B_m| < row_l1_cap`.

    Uses order-16 rational cap `scale_j = (1 + (s_j / c)^16)^(-1/16)` where `s_j` is the
    smooth upper bound `sum sqrt(x^2 + eps^2)`. Formally proved in Lean 4 to guarantee
    uniform Joint Spectral Radius contraction `< row_l1_cap < 1` under arbitrary switching.
    """
    if not cfg.contract_rows:
        return phis_stable, cross_mat
    eps_sq = cfg.l1_smooth_eps * cfg.l1_smooth_eps
    s_own = jnp.sum(jnp.sqrt(phis_stable * phis_stable + eps_sq), axis=-1)  # [K]
    s_cross = jnp.sum(jnp.sqrt(cross_mat * cross_mat + eps_sq), axis=-1)  # [K]
    s_row = s_own + s_cross
    c = cfg.row_l1_cap
    # Log-sum-exp formulation avoids float64 overflow even for huge s_row; s_row > 0 strictly
    log_s_over_c = jnp.log(s_row / c)
    log_denom = jnp.logaddexp(0.0, 16.0 * log_s_over_c) / 16.0
    scale = jnp.exp(-log_denom)  # strictly in (0, 1), and scale * s_row < c strictly!
    return phis_stable * scale[:, None], cross_mat * scale[:, None]


def compute_step_poles(
    params: PoleMovingParams,
    cfg: PoleMovingConfig,
    feat: jnp.ndarray,
    tank: jnp.ndarray,
) -> tuple[
    jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray
]:
    """Compute `(lam1_eff, lam1_stable, lam2, r_c, omega, next_tank, spend)` at one step."""
    k = cfg.n_vars
    if cfg.neural_active:
        hidden = jnp.tanh(feat @ params.net_w1 + params.net_b1)
        raw_p = (hidden @ params.net_w_pole).reshape((k, 4))
        d_eta1 = cfg.max_pole_shift * jnp.tanh(raw_p[:, 0])
        d_eta2 = cfg.max_pole_shift * jnp.tanh(raw_p[:, 1])
        d_rc = cfg.max_pole_shift * jnp.tanh(raw_p[:, 2])
        d_om = cfg.max_omega_shift * jnp.tanh(raw_p[:, 3])
    else:
        zeros = jnp.zeros((k,), dtype=jnp.float64)
        d_eta1 = zeros
        d_eta2 = zeros
        d_rc = zeros
        d_om = zeros

    lam1_stable = cfg.r_stable * jnp.tanh(params.base_eta1 + d_eta1)
    lam2 = cfg.r_secondary * jnp.tanh(params.base_eta2 + d_eta2)
    r_c = cfg.r_cycle * jax.nn.sigmoid(params.base_rc_raw + d_rc)
    omega = jnp.pi * jax.nn.sigmoid(params.base_omega_raw + d_om)

    if cfg.neural_active and cfg.escape_active:
        hidden = jnp.tanh(feat @ params.net_w1 + params.net_b1)
        u_esc = jax.nn.sigmoid(hidden @ params.net_w_esc + params.esc_bias)
        spend = cfg.drain_rate * u_esc * tank
        next_tank = (1.0 - cfg.drain_rate * u_esc) * tank + cfg.refill_rate * (
            (1.0 - u_esc) ** 2
        ) * (cfg.e_max - tank)
        boost = (cfg.max_excess / cfg.r_stable) * (spend / (cfg.drain_rate * cfg.e_max))
        lam1_eff = lam1_stable * (1.0 + boost)
    else:
        spend = jnp.zeros((k,), dtype=jnp.float64)
        next_tank = tank
        lam1_eff = lam1_stable

    return lam1_eff, lam1_stable, lam2, r_c, omega, next_tank, spend


def _coupled_predict_from_buf(
    buf4: jnp.ndarray,
    c_eq: jnp.ndarray,
    lam1_eff: jnp.ndarray,
    lam1_stable: jnp.ndarray,
    lam2: jnp.ndarray,
    r_c: jnp.ndarray,
    omega: jnp.ndarray,
    cross_mat: jnp.ndarray,
    cfg: PoleMovingConfig,
) -> jnp.ndarray:
    """Predict `z_{t+1}` via l1-contracted stable core plus tank-throttled bubble lag-1 boost."""
    phis_stable = poles_to_ar4_coeffs(lam1_stable, lam2, r_c, omega)
    phis_c, cross_c = contract_coupled_rows(phis_stable, cross_mat, cfg)
    bubble_delta_lag1 = lam1_eff - lam1_stable  # exact 0 when tank empty or escape off!
    phis_eff = phis_c.at[:, 0].add(bubble_delta_lag1)

    centered = buf4 - c_eq[None, :]  # [4, K]
    own = jnp.sum(phis_eff.T * centered, axis=0)
    cross = cross_c @ centered[0]
    return c_eq + own + cross


def pole_moving_forward(
    params: PoleMovingParams,
    cfg: PoleMovingConfig,
    z_seq: jnp.ndarray,
) -> dict[str, jnp.ndarray]:
    """Run strictly causal 1-step-ahead predictions along `z_seq [T, K]`."""
    k = cfg.n_vars
    alpha = cfg.energy_decay
    cross_mat = _masked_cross_matrix(params, cfg)

    base_lam1 = cfg.r_stable * jnp.tanh(params.base_eta1)
    base_lam2 = cfg.r_secondary * jnp.tanh(params.base_eta2)
    base_rc = cfg.r_cycle * jax.nn.sigmoid(params.base_rc_raw)
    base_om = jnp.pi * jax.nn.sigmoid(params.base_omega_raw)

    init_buf = jnp.stack([z_seq[3], z_seq[2], z_seq[1], z_seq[0]], axis=0)
    init_tank = jnp.full((k,), cfg.e_max, dtype=jnp.float64)
    init_ema = jnp.array(0.0, dtype=jnp.float64)

    def step_fn(carry: tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray], z_next_obs: jnp.ndarray):
        buf4, tank, ema = carry
        feat = _causal_features(buf4[0], buf4[1], ema)
        lam1, lam1_st, lam2, r_c, omega, next_tank, spend = compute_step_poles(
            params, cfg, feat, tank
        )
        z_pred = _coupled_predict_from_buf(
            buf4, params.c_eq, lam1, lam1_st, lam2, r_c, omega, cross_mat, cfg
        )
        z_base = _coupled_predict_from_buf(
            buf4, params.c_eq, base_lam1, base_lam1, base_lam2, base_rc, base_om, cross_mat, cfg
        )
        err_base = z_next_obs - z_base
        new_ema = (1.0 - alpha) * ema + alpha * jnp.mean(err_base * err_base)
        new_buf = jnp.concatenate([z_next_obs[None, :], buf4[:3]], axis=0)
        return (new_buf, next_tank, new_ema), (z_pred, lam1, lam2, r_c, omega, next_tank, spend)

    _, (preds, lam1s, lam2s, rcs, oms, tanks, spends) = jax.lax.scan(
        step_fn,
        (init_buf, init_tank, init_ema),
        z_seq[4:],
    )
    return {
        "preds": preds,
        "lam1": lam1s,
        "lam2": lam2s,
        "r_c": rcs,
        "omega": oms,
        "tank": tanks,
        "spend": spends,
    }


def pole_moving_forecast(
    params: PoleMovingParams,
    cfg: PoleMovingConfig,
    z_hist: jnp.ndarray,
    *,
    horizon: int = 8,
) -> dict[str, jnp.ndarray]:
    """Autonomously forecast `horizon` quarters ahead from `z_hist [T_h, K]` (`T_h >= 4`)."""
    k = cfg.n_vars
    alpha = cfg.energy_decay
    cross_mat = _masked_cross_matrix(params, cfg)

    base_lam1 = cfg.r_stable * jnp.tanh(params.base_eta1)
    base_lam2 = cfg.r_secondary * jnp.tanh(params.base_eta2)
    base_rc = cfg.r_cycle * jax.nn.sigmoid(params.base_rc_raw)
    base_om = jnp.pi * jax.nn.sigmoid(params.base_omega_raw)

    init_buf = jnp.stack([z_hist[3], z_hist[2], z_hist[1], z_hist[0]], axis=0)
    init_tank = jnp.full((k,), cfg.e_max, dtype=jnp.float64)
    init_ema = jnp.array(0.0, dtype=jnp.float64)

    def filter_fn(carry: tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray], z_obs: jnp.ndarray):
        buf4, tank, ema = carry
        feat = _causal_features(buf4[0], buf4[1], ema)
        _, _, _, _, _, next_tank, _ = compute_step_poles(params, cfg, feat, tank)
        z_base = _coupled_predict_from_buf(
            buf4, params.c_eq, base_lam1, base_lam1, base_lam2, base_rc, base_om, cross_mat, cfg
        )
        err_base = z_obs - z_base
        new_ema = (1.0 - alpha) * ema + alpha * jnp.mean(err_base * err_base)
        new_buf = jnp.concatenate([z_obs[None, :], buf4[:3]], axis=0)
        return (new_buf, next_tank, new_ema), None

    (last_buf, last_tank, last_ema), _ = jax.lax.scan(
        filter_fn, (init_buf, init_tank, init_ema), z_hist[4:]
    )

    def rollout_fn(carry: tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray], _):
        buf4, tank, ema = carry
        feat = _causal_features(buf4[0], buf4[1], ema)
        lam1, lam1_st, lam2, r_c, omega, next_tank, spend = compute_step_poles(
            params, cfg, feat, tank
        )
        z_next = _coupled_predict_from_buf(
            buf4, params.c_eq, lam1, lam1_st, lam2, r_c, omega, cross_mat, cfg
        )
        next_buf = jnp.concatenate([z_next[None, :], buf4[:3]], axis=0)
        next_ema = (1.0 - alpha) * ema
        return (next_buf, next_tank, next_ema), (z_next, lam1, r_c, omega, next_tank, spend)

    _, (z_preds, lam1s, rcs, oms, tanks, spends) = jax.lax.scan(
        rollout_fn,
        (last_buf, last_tank, last_ema),
        xs=None,
        length=horizon,
    )
    return {
        "preds": z_preds,
        "lam1": lam1s,
        "r_c": rcs,
        "omega": oms,
        "tank": tanks,
        "spend": spends,
    }


def pole_moving_loss(
    params: PoleMovingParams,
    cfg: PoleMovingConfig,
    z_seq: jnp.ndarray,
    valid_mask: jnp.ndarray,
    *,
    multistep_horizons: tuple[int, ...] = (1, 2, 4, 8),
    pole_shift_l2: float = 0.15,
    escape_l2: float = 0.20,
    weight_l2: float = 0.12,
    cross_l2: float = 0.15,
    base_l2: float = 0.08,
    rollout_stride: int = 2,
) -> jnp.ndarray:
    """Strictly masked multi-step Huber forecasting loss with Minnesota-like shrinkage."""
    t_len = z_seq.shape[0]
    k = cfg.n_vars
    alpha = cfg.energy_decay
    delta = cfg.huber_delta
    cross_mat = _masked_cross_matrix(params, cfg)

    base_lam1 = cfg.r_stable * jnp.tanh(params.base_eta1)
    base_lam2 = cfg.r_secondary * jnp.tanh(params.base_eta2)
    base_rc = cfg.r_cycle * jax.nn.sigmoid(params.base_rc_raw)
    base_om = jnp.pi * jax.nn.sigmoid(params.base_omega_raw)

    init_buf = jnp.stack([z_seq[3], z_seq[2], z_seq[1], z_seq[0]], axis=0)
    init_tank = jnp.full((k,), cfg.e_max, dtype=jnp.float64)
    init_ema = jnp.array(0.0, dtype=jnp.float64)

    def filter_step(
        carry: tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray],
        inp: tuple[jnp.ndarray, jnp.ndarray],
    ):
        buf4, tank, ema = carry
        z_obs, m_obs = inp
        feat = _causal_features(buf4[0], buf4[1], ema)
        lam1, lam1_st, lam2, r_c, omega, next_tank, spend = compute_step_poles(
            params, cfg, feat, tank
        )
        z_pred = _coupled_predict_from_buf(
            buf4, params.c_eq, lam1, lam1_st, lam2, r_c, omega, cross_mat, cfg
        )
        z_base = _coupled_predict_from_buf(
            buf4, params.c_eq, base_lam1, base_lam1, base_lam2, base_rc, base_om, cross_mat, cfg
        )
        err_base = z_obs - z_base
        new_ema = (1.0 - alpha) * ema + alpha * jnp.mean(err_base * err_base) * m_obs
        new_buf = jnp.concatenate([z_obs[None, :], buf4[:3]], axis=0)
        out_buf = m_obs * new_buf + (1.0 - m_obs) * buf4
        out_tank = m_obs * next_tank + (1.0 - m_obs) * tank
        return (out_buf, out_tank, new_ema), (z_pred, buf4, tank, ema, lam1, lam2, r_c, spend)

    _, (preds_1, bufs_all, tanks_all, emas_all, lam1s, lam2s, rcs, spends) = jax.lax.scan(
        filter_step,
        (init_buf, init_tank, init_ema),
        (z_seq[4:], valid_mask[4:]),
    )

    mask_1 = valid_mask[3:-1] * valid_mask[4:]
    denom_1 = jnp.maximum(jnp.sum(mask_1), 1.0)
    err_1 = z_seq[4:] - preds_1
    mse_1 = jnp.sum(jnp.mean(_pseudo_huber(err_1, delta), axis=-1) * mask_1) / denom_1

    # Strided multi-step autonomous rollouts
    max_h = max(multistep_horizons)
    s_bufs = bufs_all[::rollout_stride]
    s_tanks = tanks_all[::rollout_stride]
    s_emas = emas_all[::rollout_stride]

    def rollout_from_t(buf0: jnp.ndarray, tank0: jnp.ndarray, ema0: jnp.ndarray) -> jnp.ndarray:
        def rstep(carry: tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray], _):
            b4, tk, em = carry
            ft = _causal_features(b4[0], b4[1], em)
            l1, l1_st, l2, rc, om, ntk, _ = compute_step_poles(params, cfg, ft, tk)
            zn = _coupled_predict_from_buf(
                b4, params.c_eq, l1, l1_st, l2, rc, om, cross_mat, cfg
            )
            nb = jnp.concatenate([zn[None, :], b4[:3]], axis=0)
            return (nb, ntk, (1.0 - alpha) * em), zn

        _, zs = jax.lax.scan(rstep, (buf0, tank0, ema0), xs=None, length=max_h)
        return zs

    all_rollouts = jax.vmap(rollout_from_t)(s_bufs, s_tanks, s_emas)
    orig_pos_list = list(range(3, t_len - 1, rollout_stride))

    multi_mse = jnp.array(0.0, dtype=jnp.float64)
    n_h = 0
    for h in multistep_horizons:
        if h == 1:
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
        n_h += 1
    if n_h > 0:
        multi_mse = multi_mse / float(n_h)

    shift_sq = (
        jnp.mean((lam1s - base_lam1[None, :]) ** 2, axis=-1)
        + jnp.mean((lam2s - base_lam2[None, :]) ** 2, axis=-1)
        + jnp.mean((rcs - base_rc[None, :]) ** 2, axis=-1)
    )
    shift_reg = jnp.sum(shift_sq * mask_1) / denom_1
    esc_reg = jnp.sum(jnp.mean(spends * spends, axis=-1) * mask_1) / denom_1
    mlp_reg = (
        jnp.mean(params.net_w1 * params.net_w1)
        + jnp.mean(params.net_b1 * params.net_b1)
        + jnp.mean(params.net_w_pole * params.net_w_pole)
        + jnp.mean(params.net_w_esc * params.net_w_esc)
    )
    cross_reg = jnp.mean(cross_mat * cross_mat)

    if len(cfg.prior_lam1) == k:
        prior_l1 = jnp.asarray(cfg.prior_lam1, dtype=jnp.float64)
    else:
        prior_l1 = jnp.full((k,), 0.40, dtype=jnp.float64)
    base_reg = (
        jnp.mean((base_lam1 - prior_l1) ** 2)
        + jnp.mean(base_lam2 * base_lam2)
        + jnp.mean(base_rc * base_rc)
        + 0.15 * jnp.mean(params.c_eq * params.c_eq)
    )

    return (
        0.5 * mse_1
        + 0.5 * multi_mse
        + pole_shift_l2 * shift_reg
        + escape_l2 * esc_reg
        + weight_l2 * mlp_reg
        + cross_l2 * cross_reg
        + base_l2 * base_reg
    )
