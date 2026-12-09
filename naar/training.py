"""Deterministic float64 JAX multi-start cosine-Adam training for neural AR models.

Provides both single-window fitting and leakage-free batched `jax.vmap` rolling-origin
fitting, where every future row `t > origin_idx` is physically overwritten with `0.0`
before entering any JAX computation.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np

from naar.clock_warped_var import (
    ClockWarpedConfig,
    ClockWarpedParams,
    clock_warped_forecast,
    clock_warped_forward,
    clock_warped_loss,
    init_clock_warped_params,
)
from naar.data import reject_non_finite
from naar.pole_moving_ar import (
    PoleMovingConfig,
    PoleMovingParams,
    init_pole_moving_params,
    pole_moving_forecast,
    pole_moving_forward,
    pole_moving_loss,
)

jax.config.update("jax_enable_x64", True)


@dataclass(frozen=True)
class TrainConfig:
    """Deterministic float64 cosine-Adam training hyperparameters."""

    steps: int = 320
    lr: float = 3.0e-2
    min_lr_ratio: float = 0.02
    grad_clip_norm: float = 2.0
    n_starts: int = 3
    seed: int = 20261208
    beta1: float = 0.9
    beta2: float = 0.999
    eps: float = 1e-8


def _global_norm[ParamsT](tree: ParamsT) -> jnp.ndarray:
    leaves = jax.tree_util.tree_leaves(tree)
    sq_sum = sum(jnp.sum(x * x) for x in leaves)
    return jnp.sqrt(sq_sum + 1e-30)


def _cosine_adam_minimize[ParamsT](
    loss_fn: Callable[[ParamsT], jnp.ndarray],
    init_params: ParamsT,
    tcfg: TrainConfig,
) -> tuple[ParamsT, jnp.ndarray, jnp.ndarray]:
    """Run deterministic cosine-decayed Adam inside `lax.scan`, tracking best iterate."""
    m0 = jax.tree_util.tree_map(jnp.zeros_like, init_params)
    v0 = jax.tree_util.tree_map(jnp.zeros_like, init_params)
    init_loss = loss_fn(init_params)

    val_and_grad = jax.value_and_grad(loss_fn)
    total_steps = max(tcfg.steps, 1)

    def body_fn(carry, step_idx):
        params, m, v, best_params, best_loss = carry
        loss, grads = val_and_grad(params)
        gnorm = _global_norm(grads)
        clip_scale = jnp.minimum(1.0, tcfg.grad_clip_norm / jnp.maximum(gnorm, 1e-12))
        grads_c = jax.tree_util.tree_map(lambda g: g * clip_scale, grads)

        t_f = jnp.asarray(step_idx + 1, dtype=jnp.float64)
        step_frac = jnp.asarray(step_idx, dtype=jnp.float64) / total_steps
        cos_frac = 0.5 * (1.0 + jnp.cos(jnp.pi * step_frac))
        lr_t = tcfg.lr * (tcfg.min_lr_ratio + (1.0 - tcfg.min_lr_ratio) * cos_frac)

        m_new = jax.tree_util.tree_map(
            lambda mi, gi: tcfg.beta1 * mi + (1.0 - tcfg.beta1) * gi, m, grads_c
        )
        v_new = jax.tree_util.tree_map(
            lambda vi, gi: tcfg.beta2 * vi + (1.0 - tcfg.beta2) * (gi * gi), v, grads_c
        )
        bc1 = 1.0 - (tcfg.beta1**t_f)
        bc2 = 1.0 - (tcfg.beta2**t_f)
        params_new = jax.tree_util.tree_map(
            lambda p, mi, vi: p - lr_t * (mi / bc1) / (jnp.sqrt(vi / bc2) + tcfg.eps),
            params,
            m_new,
            v_new,
        )

        # Keep best finite iterate
        is_better = jnp.isfinite(loss) & (loss < best_loss)
        best_params = jax.tree_util.tree_map(
            lambda bp, cp: jnp.where(is_better, cp, bp), best_params, params
        )
        best_loss = jnp.where(is_better, loss, best_loss)
        return (params_new, m_new, v_new, best_params, best_loss), loss

    (final_params, _, _, best_params, best_loss), history = jax.lax.scan(
        body_fn,
        (init_params, m0, v0, init_params, init_loss),
        jnp.arange(total_steps, dtype=jnp.int32),
    )
    final_loss = loss_fn(final_params)
    is_final_better = jnp.isfinite(final_loss) & (final_loss < best_loss)
    best_params = jax.tree_util.tree_map(
        lambda bp, fp: jnp.where(is_final_better, fp, bp), best_params, final_params
    )
    best_loss = jnp.where(is_final_better, final_loss, best_loss)
    return best_params, best_loss, history


@dataclass(frozen=True)
class FittedClockWarped:
    """Trained ClockWarpedVAR bundle with standardization statistics and diagnostics."""

    params: ClockWarpedParams
    cfg: ClockWarpedConfig
    mu: np.ndarray
    sd: np.ndarray
    train_loss: float
    in_sample_dts: np.ndarray


@dataclass(frozen=True)
class FittedPoleMoving:
    """Trained PoleMovingAR bundle with standardization statistics and pole trajectories."""

    params: PoleMovingParams
    cfg: PoleMovingConfig
    mu: np.ndarray
    sd: np.ndarray
    train_loss: float
    in_sample_lam1: np.ndarray
    in_sample_lam2: np.ndarray
    in_sample_rc: np.ndarray
    in_sample_omega: np.ndarray
    in_sample_tank: np.ndarray
    in_sample_spend: np.ndarray


def _standardize_strict(y_train: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    y = reject_non_finite(y_train, "train.y_train")
    mu = np.mean(y, axis=0)
    sd = np.maximum(np.std(y, axis=0), 1e-6)
    z = (y - mu) / sd
    return z, mu, sd


def fit_clock_warped(
    y_train: np.ndarray,
    cfg: ClockWarpedConfig | None = None,
    tcfg: TrainConfig | None = None,
) -> FittedClockWarped:
    """Fit ClockWarpedVAR strictly on `y_train [T, K]` via multi-start cosine Adam."""
    if cfg is None:
        cfg = ClockWarpedConfig(n_vars=y_train.shape[1])
    if tcfg is None:
        tcfg = TrainConfig()
    z_np, mu, sd = _standardize_strict(y_train)
    t_len = z_np.shape[0]
    z_j = jnp.asarray(z_np, dtype=jnp.float64)
    mask_j = jnp.ones((t_len,), dtype=jnp.float64)

    def _fit_one(key: jax.Array, zero_init: bool):
        p0 = init_clock_warped_params(cfg, key, zero_init_clock=zero_init)
        return _cosine_adam_minimize(
            lambda p: clock_warped_loss(p, cfg, z_j, mask_j),
            p0,
            tcfg,
        )

    best_p: ClockWarpedParams | None = None
    best_l = float("inf")
    base_key = jax.random.PRNGKey(tcfg.seed)
    for s in range(tcfg.n_starts):
        k_s = jax.random.fold_in(base_key, s)
        p_s, l_s, _ = jax.jit(lambda k, zi=(s == 0): _fit_one(k, zi))(k_s)
        l_val = float(l_s)
        if not np.isfinite(l_val):
            raise RuntimeError(f"Non-finite training loss in ClockWarpedVAR start {s}: {l_val}")
        if l_val < best_l:
            best_l = l_val
            best_p = p_s
    assert best_p is not None
    _, dts_j, _ = jax.jit(lambda p: clock_warped_forward(p, cfg, z_j))(best_p)
    dts_np = reject_non_finite(np.asarray(dts_j), "clock_warped.dts")
    return FittedClockWarped(
        params=best_p,
        cfg=cfg,
        mu=mu,
        sd=sd,
        train_loss=best_l,
        in_sample_dts=dts_np,
    )


def forecast_clock_warped_fitted(
    fitted: FittedClockWarped,
    y_hist: np.ndarray,
    *,
    horizon: int = 8,
) -> tuple[np.ndarray, np.ndarray]:
    """Produce original-unit `[horizon, K]` forecasts and future clock speeds `[horizon]`."""
    y = reject_non_finite(y_hist, "clock_warped.y_hist")
    z_hist = jnp.asarray((y - fitted.mu) / fitted.sd, dtype=jnp.float64)
    z_pred, f_dts = jax.jit(
        lambda p, zh: clock_warped_forecast(p, fitted.cfg, zh, horizon=horizon)
    )(fitted.params, z_hist)
    preds = np.asarray(z_pred) * fitted.sd + fitted.mu
    return reject_non_finite(preds, "clock_warped.forecast"), reject_non_finite(
        np.asarray(f_dts), "clock_warped.future_dts"
    )


def fit_pole_moving(
    y_train: np.ndarray,
    cfg: PoleMovingConfig | None = None,
    tcfg: TrainConfig | None = None,
) -> FittedPoleMoving:
    """Fit PoleMovingAR / PoleMovingVAR strictly on `y_train [T, K]`."""
    if cfg is None:
        cfg = PoleMovingConfig(n_vars=y_train.shape[1])
    if tcfg is None:
        tcfg = TrainConfig()
    z_np, mu, sd = _standardize_strict(y_train)
    t_len = z_np.shape[0]
    if t_len <= 6:
        raise ValueError(f"Need > 6 observations for PoleMovingAR(4), got {t_len}.")
    z_j = jnp.asarray(z_np, dtype=jnp.float64)
    mask_j = jnp.ones((t_len,), dtype=jnp.float64)

    def _fit_one(key: jax.Array, zero_init: bool):
        p0 = init_pole_moving_params(cfg, key, zero_init_neural=zero_init)
        return _cosine_adam_minimize(
            lambda p: pole_moving_loss(p, cfg, z_j, mask_j),
            p0,
            tcfg,
        )

    best_p: PoleMovingParams | None = None
    best_l = float("inf")
    base_key = jax.random.PRNGKey(tcfg.seed)
    for s in range(tcfg.n_starts):
        k_s = jax.random.fold_in(base_key, s)
        p_s, l_s, _ = jax.jit(lambda k, zi=(s == 0): _fit_one(k, zi))(k_s)
        l_val = float(l_s)
        if not np.isfinite(l_val):
            raise RuntimeError(f"Non-finite training loss in PoleMovingAR start {s}: {l_val}")
        if l_val < best_l:
            best_l = l_val
            best_p = p_s
    assert best_p is not None
    diag = jax.jit(lambda p: pole_moving_forward(p, cfg, z_j))(best_p)
    return FittedPoleMoving(
        params=best_p,
        cfg=cfg,
        mu=mu,
        sd=sd,
        train_loss=best_l,
        in_sample_lam1=reject_non_finite(np.asarray(diag["lam1"]), "pole.lam1"),
        in_sample_lam2=reject_non_finite(np.asarray(diag["lam2"]), "pole.lam2"),
        in_sample_rc=reject_non_finite(np.asarray(diag["r_c"]), "pole.rc"),
        in_sample_omega=reject_non_finite(np.asarray(diag["omega"]), "pole.omega"),
        in_sample_tank=reject_non_finite(np.asarray(diag["tank"]), "pole.tank"),
        in_sample_spend=reject_non_finite(np.asarray(diag["spend"]), "pole.spend"),
    )


def forecast_pole_moving_fitted(
    fitted: FittedPoleMoving,
    y_hist: np.ndarray,
    *,
    horizon: int = 8,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Produce original-unit `[horizon, K]` forecasts and future pole/tank trajectories."""
    y = reject_non_finite(y_hist, "pole.y_hist")
    z_hist = jnp.asarray((y - fitted.mu) / fitted.sd, dtype=jnp.float64)
    out = jax.jit(lambda p, zh: pole_moving_forecast(p, fitted.cfg, zh, horizon=horizon))(
        fitted.params, z_hist
    )
    preds = np.asarray(out["preds"]) * fitted.sd + fitted.mu
    diag = {
        k: reject_non_finite(np.asarray(v), f"pole.forecast.{k}")
        for k, v in out.items()
        if k != "preds"
    }
    return reject_non_finite(preds, "pole.forecast"), diag


def _prepare_masked_rolling_batch(
    values: np.ndarray,
    origin_indices: list[int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build physically zero-masked `[N_orig, T_max, K]` standardized batch with zero leakage.

    For origin index `t_o`, ONLY rows `0..t_o` are used to compute `mu`, `sd`, and `z_padded`;
    all rows `t > t_o` are overwritten with exact `0.0` and `mask = 0.0`.
    """
    vals = reject_non_finite(values, "rolling.values")
    n_orig = len(origin_indices)
    t_max = max(origin_indices) + 1
    k = vals.shape[1]
    z_pad = np.zeros((n_orig, t_max, k), dtype=np.float64)
    masks = np.zeros((n_orig, t_max), dtype=np.float64)
    mus = np.zeros((n_orig, k), dtype=np.float64)
    sds = np.ones((n_orig, k), dtype=np.float64)
    for i, t_o in enumerate(origin_indices):
        y_sub = vals[: t_o + 1]
        mu_i = np.mean(y_sub, axis=0)
        sd_i = np.maximum(np.std(y_sub, axis=0), 1e-6)
        mus[i] = mu_i
        sds[i] = sd_i
        z_pad[i, : t_o + 1] = (y_sub - mu_i) / sd_i
        masks[i, : t_o + 1] = 1.0
    return z_pad, masks, mus, sds


def rolling_fit_and_forecast_clock_warped(
    values: np.ndarray,
    origin_indices: list[int],
    cfg: ClockWarpedConfig,
    tcfg: TrainConfig,
    *,
    horizon: int = 8,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit all rolling origins simultaneously via `jax.vmap` and emit `[N_orig, H, K]` forecasts.

    Returns `(preds [N_orig, H, K], origin_dts [N_orig, H])`.
    """
    z_pad, masks, mus, sds = _prepare_masked_rolling_batch(values, origin_indices)
    n_orig = len(origin_indices)
    z_pad_j = jnp.asarray(z_pad, dtype=jnp.float64)
    masks_j = jnp.asarray(masks, dtype=jnp.float64)

    base_key = jax.random.PRNGKey(tcfg.seed)

    def _fit_origin_start(z_seq: jnp.ndarray, mask: jnp.ndarray, key: jax.Array, zero_init: bool):
        p0 = init_clock_warped_params(cfg, key, zero_init_clock=zero_init)
        p_best, l_best, _ = _cosine_adam_minimize(
            lambda p: clock_warped_loss(p, cfg, z_seq, mask),
            p0,
            tcfg,
        )
        return p_best, l_best

    # Train each start across all origins in parallel via vmap, then select lowest in-sample loss
    fit_vmap_zero = jax.jit(
        jax.vmap(lambda z, m, k: _fit_origin_start(z, m, k, True), in_axes=(0, 0, 0))
    )
    fit_vmap_rand = jax.jit(
        jax.vmap(lambda z, m, k: _fit_origin_start(z, m, k, False), in_axes=(0, 0, 0))
    )

    all_params = []
    all_losses = []
    for s in range(tcfg.n_starts):
        start_key = jax.random.fold_in(base_key, s)
        keys_s = jax.vmap(lambda idx, sk=start_key: jax.random.fold_in(sk, idx))(
            jnp.arange(n_orig, dtype=jnp.int32)
        )
        p_s, l_s = (fit_vmap_zero if s == 0 else fit_vmap_rand)(z_pad_j, masks_j, keys_s)
        all_params.append(p_s)
        all_losses.append(l_s)

    losses_stack = jnp.stack(all_losses, axis=0)  # [n_starts, N_orig]
    if not bool(jnp.all(jnp.isfinite(losses_stack))):
        raise RuntimeError("Non-finite loss encountered in batched ClockWarpedVAR rolling fit.")
    best_start = jnp.argmin(losses_stack, axis=0)  # [N_orig]

    # Gather winning PyTree per origin
    def _gather(leaf_list):
        stacked = jnp.stack(leaf_list, axis=0)  # [n_starts, N_orig, ...]
        idx = jnp.arange(n_orig, dtype=jnp.int32)
        return stacked[best_start, idx]

    best_params = jax.tree_util.tree_map(
        lambda *leaves: _gather(leaves), *all_params
    )

    # Strictly causal forecast from each origin's exact unpadded prefix
    preds = np.empty((n_orig, horizon, cfg.n_vars), dtype=np.float64)
    fut_dts = np.empty((n_orig, horizon), dtype=np.float64)
    forecast_jit = jax.jit(lambda p, zh: clock_warped_forecast(p, cfg, zh, horizon=horizon))
    for i, t_o in enumerate(origin_indices):
        p_i = jax.tree_util.tree_map(lambda arr, idx=i: arr[idx], best_params)
        zh_i = jnp.asarray(z_pad[i, : t_o + 1], dtype=jnp.float64)
        zp_i, dt_i = forecast_jit(p_i, zh_i)
        preds[i] = np.asarray(zp_i) * sds[i] + mus[i]
        fut_dts[i] = np.asarray(dt_i)

    return reject_non_finite(preds, "clock_warped.rolling_preds"), reject_non_finite(
        fut_dts, "clock_warped.rolling_dts"
    )


def rolling_fit_and_forecast_pole_moving(
    values: np.ndarray,
    origin_indices: list[int],
    cfg: PoleMovingConfig,
    tcfg: TrainConfig,
    *,
    horizon: int = 8,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit all rolling origins simultaneously via `jax.vmap` and emit `[N_orig, H, K]` forecasts.

    Returns `(preds [N_orig, H, K], origin_lam1 [N_orig, H, K])`.
    """
    z_pad, masks, mus, sds = _prepare_masked_rolling_batch(values, origin_indices)
    n_orig = len(origin_indices)
    z_pad_j = jnp.asarray(z_pad, dtype=jnp.float64)
    masks_j = jnp.asarray(masks, dtype=jnp.float64)

    base_key = jax.random.PRNGKey(tcfg.seed)

    def _fit_origin_start(z_seq: jnp.ndarray, mask: jnp.ndarray, key: jax.Array, zero_init: bool):
        p0 = init_pole_moving_params(cfg, key, zero_init_neural=zero_init)
        p_best, l_best, _ = _cosine_adam_minimize(
            lambda p: pole_moving_loss(p, cfg, z_seq, mask),
            p0,
            tcfg,
        )
        return p_best, l_best

    fit_vmap_zero = jax.jit(
        jax.vmap(lambda z, m, k: _fit_origin_start(z, m, k, True), in_axes=(0, 0, 0))
    )
    fit_vmap_rand = jax.jit(
        jax.vmap(lambda z, m, k: _fit_origin_start(z, m, k, False), in_axes=(0, 0, 0))
    )

    all_params = []
    all_losses = []
    for s in range(tcfg.n_starts):
        start_key = jax.random.fold_in(base_key, s)
        keys_s = jax.vmap(lambda idx, sk=start_key: jax.random.fold_in(sk, idx))(
            jnp.arange(n_orig, dtype=jnp.int32)
        )
        p_s, l_s = (fit_vmap_zero if s == 0 else fit_vmap_rand)(z_pad_j, masks_j, keys_s)
        all_params.append(p_s)
        all_losses.append(l_s)

    losses_stack = jnp.stack(all_losses, axis=0)
    if not bool(jnp.all(jnp.isfinite(losses_stack))):
        raise RuntimeError("Non-finite loss encountered in batched PoleMovingAR rolling fit.")
    best_start = jnp.argmin(losses_stack, axis=0)

    def _gather(leaf_list):
        stacked = jnp.stack(leaf_list, axis=0)
        idx = jnp.arange(n_orig, dtype=jnp.int32)
        return stacked[best_start, idx]

    best_params = jax.tree_util.tree_map(
        lambda *leaves: _gather(leaves), *all_params
    )

    preds = np.empty((n_orig, horizon, cfg.n_vars), dtype=np.float64)
    fut_lam1 = np.empty((n_orig, horizon, cfg.n_vars), dtype=np.float64)
    forecast_jit = jax.jit(lambda p, zh: pole_moving_forecast(p, cfg, zh, horizon=horizon))
    for i, t_o in enumerate(origin_indices):
        p_i = jax.tree_util.tree_map(lambda arr, idx=i: arr[idx], best_params)
        zh_i = jnp.asarray(z_pad[i, : t_o + 1], dtype=jnp.float64)
        out_i = forecast_jit(p_i, zh_i)
        preds[i] = np.asarray(out_i["preds"]) * sds[i] + mus[i]
        fut_lam1[i] = np.asarray(out_i["lam1"])

    return reject_non_finite(preds, "pole_moving.rolling_preds"), reject_non_finite(
        fut_lam1, "pole_moving.rolling_lam1"
    )
