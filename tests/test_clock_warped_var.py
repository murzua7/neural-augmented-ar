"""Verification suite for Idea 1: Clock-Warped VAR (stability, nesting, JAX, FD, MMS)."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.scipy.linalg import expm

from naar.clock_warped_var import (
    ClockWarpedConfig,
    clock_warped_forecast,
    clock_warped_forward,
    clock_warped_loss,
    hurwitz_generator,
    init_clock_warped_params,
)
from naar.training import TrainConfig, fit_clock_warped, forecast_clock_warped_fitted

jax.config.update("jax_enable_x64", True)


def _flatten_params(tree) -> np.ndarray:
    leaves = jax.tree_util.tree_leaves(tree)
    return np.concatenate([np.asarray(x, dtype=np.float64).reshape(-1) for x in leaves])


def _unflatten_like(vec: np.ndarray, template):
    leaves, treedef = jax.tree_util.tree_flatten(template)
    out = []
    pos = 0
    for leaf in leaves:
        size = int(np.prod(leaf.shape))
        out.append(jnp.asarray(vec[pos : pos + size].reshape(leaf.shape), dtype=jnp.float64))
        pos += size
    return jax.tree_util.tree_unflatten(treedef, out)


def test_hurwitz_stability_across_extreme_random_parameters() -> None:
    cfg = ClockWarpedConfig(n_vars=5)
    rng = np.random.default_rng(42)
    for trial in range(30):
        p = init_clock_warped_params(cfg, jax.random.PRNGKey(trial), zero_init_clock=False)
        scale = 3.0 if trial % 2 == 0 else 0.1
        p_ext = p._replace(
            m_mat=jnp.asarray(rng.normal(0.0, scale, (5, 5))),
            w_mat=jnp.asarray(rng.normal(0.0, scale, (5, 5))),
            l_mat=jnp.asarray(rng.normal(0.0, scale, (5, 5))),
        )
        g_mat = np.asarray(hurwitz_generator(p_ext, cfg))
        eigs_g = np.linalg.eigvals(g_mat)
        assert float(np.max(np.real(eigs_g))) < 0.0
        for dt in (0.05, 1.0, 5.0, 25.0):
            phi = np.asarray(expm(jnp.asarray(g_mat * dt)))
            rho = float(np.max(np.abs(np.linalg.eigvals(phi))))
            assert rho < 1.0 + 1e-12


def test_exact_classical_nesting_and_forward_forecast_parity() -> None:
    cfg_on = ClockWarpedConfig(n_vars=4, clock_active=True)
    cfg_off = ClockWarpedConfig(n_vars=4, clock_active=False)
    p0 = init_clock_warped_params(cfg_on, jax.random.PRNGKey(7), zero_init_clock=True)

    rng = np.random.default_rng(7)
    z_seq = jnp.asarray(rng.normal(0.0, 1.0, (24, 4)), dtype=jnp.float64)

    preds_zero, dts_zero, log_dts_zero = clock_warped_forward(p0, cfg_on, z_seq)
    preds_off, dts_off, log_dts_off = clock_warped_forward(p0, cfg_off, z_seq)

    np.testing.assert_allclose(np.asarray(dts_zero), 1.0, atol=1e-15, rtol=0.0)
    np.testing.assert_allclose(np.asarray(log_dts_zero), 0.0, atol=1e-15, rtol=0.0)
    np.testing.assert_allclose(np.asarray(dts_off), 1.0, atol=1e-15, rtol=0.0)
    np.testing.assert_allclose(np.asarray(preds_zero), np.asarray(preds_off), atol=1e-14, rtol=0.0)

    # Exact linear VAR(1) formula check
    phi = np.asarray(expm(hurwitz_generator(p0, cfg_on)))
    c_eq = np.asarray(p0.c_eq)
    expected = c_eq[None, :] + (np.asarray(z_seq[:-1]) - c_eq[None, :]) @ phi.T
    np.testing.assert_allclose(np.asarray(preds_zero), expected, atol=1e-14, rtol=0.0)

    # Forward vs Forecast bit-identity for non-zero neural clock weights
    p_nz = init_clock_warped_params(cfg_on, jax.random.PRNGKey(11), zero_init_clock=False)
    fwd_preds, fwd_dts, _ = clock_warped_forward(p_nz, cfg_on, z_seq)
    fc_preds, fc_dts = clock_warped_forecast(p_nz, cfg_on, z_seq[:-1], horizon=1)
    np.testing.assert_allclose(np.asarray(fwd_preds[-1]), np.asarray(fc_preds[0]), atol=1e-14)
    np.testing.assert_allclose(float(fwd_dts[-1]), float(fc_dts[0]), atol=1e-14)


def test_long_horizon_non_explosion_under_extreme_clock_weights() -> None:
    cfg = ClockWarpedConfig(n_vars=5, clock_active=True)
    p = init_clock_warped_params(cfg, jax.random.PRNGKey(3), zero_init_clock=False)
    p_wild = p._replace(clock_w2=p.clock_w2 * 50.0, w_mat=jnp.ones((5, 5)) * 0.5)
    z_hist = jnp.ones((10, 5), dtype=jnp.float64) * 5.0
    preds, dts = clock_warped_forecast(p_wild, cfg, z_hist, horizon=100)
    preds_np = np.asarray(preds)
    dts_np = np.asarray(dts)
    assert np.all(np.isfinite(preds_np))
    lo_dt = np.exp(-cfg.max_log_dt) - 1e-12
    hi_dt = np.exp(cfg.max_log_dt) + 1e-12
    assert np.all((dts_np >= lo_dt) & (dts_np <= hi_dt))
    assert float(np.linalg.norm(preds_np[-1] - np.asarray(p_wild.c_eq))) < 0.25


def test_jax_jit_vmap_boundary_grad_and_central_fd_fidelity() -> None:
    cfg = ClockWarpedConfig(n_vars=3, hidden_dim=8, clock_active=True)
    p = init_clock_warped_params(cfg, jax.random.PRNGKey(19), zero_init_clock=False)
    rng = np.random.default_rng(19)
    z_batch = jnp.asarray(rng.normal(0.0, 1.0, (4, 18, 3)), dtype=jnp.float64)
    mask_batch = jnp.ones((4, 18), dtype=jnp.float64).at[1, 14:].set(0.0)
    z_batch = z_batch.at[1, 14:].set(0.0)

    # 1. jit(vmap) parity against eager
    loss_eager = jnp.stack([clock_warped_loss(p, cfg, z_batch[i], mask_batch[i]) for i in range(4)])
    loss_vmap = jax.jit(jax.vmap(lambda z, m: clock_warped_loss(p, cfg, z, m)))(z_batch, mask_batch)
    np.testing.assert_allclose(
        np.asarray(loss_vmap), np.asarray(loss_eager), atol=1e-12, rtol=1e-12
    )

    # 2. Boundary & zero-input reverse-mode gradients strictly finite
    for z_test in (
        jnp.zeros((18, 3), dtype=jnp.float64),
        jnp.full((18, 3), 8.0, dtype=jnp.float64),
        z_batch[1],
    ):
        g_b = jax.grad(
            lambda params, zt=z_test: clock_warped_loss(params, cfg, zt, mask_batch[1])
        )(p)
        flat_g = _flatten_params(g_b)
        assert np.all(np.isfinite(flat_g))

    # 3. 6-digit central finite-difference gradient check (cosine >= 0.99999, 0 sign flips)
    z_one = z_batch[0]
    m_one = mask_batch[0]
    loss_fn = jax.jit(lambda params: clock_warped_loss(params, cfg, z_one, m_one))
    grad_ad = _flatten_params(jax.grad(loss_fn)(p))
    theta0 = _flatten_params(p)
    eps = 1e-6
    grad_fd = np.empty_like(theta0)
    for j in range(theta0.size):
        e = np.zeros_like(theta0)
        e[j] = eps
        lp = float(loss_fn(_unflatten_like(theta0 + e, p)))
        lm = float(loss_fn(_unflatten_like(theta0 - e, p)))
        grad_fd[j] = (lp - lm) / (2.0 * eps)

    cos = float(np.dot(grad_ad, grad_fd) / (np.linalg.norm(grad_ad) * np.linalg.norm(grad_fd)))
    assert cos >= 0.999999, f"ClockWarpedVAR FD cosine {cos:.10f} < 0.999999"
    active = np.abs(grad_fd) > 1e-7
    sign_flips = int(np.sum(np.sign(grad_ad[active]) != np.sign(grad_fd[active])))
    assert sign_flips == 0, f"ClockWarpedVAR FD sign flips: {sign_flips}"


def test_nan_rejection_and_synthetic_clock_recovery() -> None:
    cfg = ClockWarpedConfig(n_vars=2, hidden_dim=8, clock_active=True)
    y_bad = np.ones((20, 2), dtype=np.float64)
    y_bad[5, 1] = np.nan
    with pytest.raises(ValueError, match="Non-finite"):
        fit_clock_warped(y_bad, cfg, TrainConfig(steps=10, n_starts=1))

    # Method of Manufactured Solutions: time accelerates 2.6x during high-amplitude regimes
    rng = np.random.default_rng(123)
    g_true = np.array([[-0.35, 0.20], [-0.15, -0.45]], dtype=np.float64)
    t_total = 180
    z = np.zeros((t_total, 2), dtype=np.float64)
    dt_true = np.ones(t_total - 1, dtype=np.float64)
    for t in range(t_total - 1):
        # Smooth state-dependent time dilation
        stress = float(np.mean(z[t] ** 2))
        dt_t = 0.65 + 2.0 * (1.0 / (1.0 + np.exp(-(stress - 1.2))))
        dt_true[t] = dt_t
        phi_t = np.asarray(expm(jnp.asarray(g_true * dt_t)))
        shock_scale = np.sqrt(dt_t) * 0.45
        z[t + 1] = phi_t @ z[t] + rng.normal(0.0, shock_scale, size=2)

    y_train, y_val = z[:140], z[140:]
    tcfg = TrainConfig(steps=220, lr=3e-2, n_starts=2, seed=55)
    fit_static = fit_clock_warped(
        y_train, ClockWarpedConfig(n_vars=2, hidden_dim=8, clock_active=False), tcfg
    )
    fit_warped = fit_clock_warped(
        y_train, ClockWarpedConfig(n_vars=2, hidden_dim=8, clock_active=True), tcfg
    )

    corr = float(np.corrcoef(fit_warped.in_sample_dts, dt_true[:139])[0, 1])
    assert corr > 0.45, f"Expected learned clock correlation > 0.45 with true clock, got {corr:.3f}"
    assert fit_warped.train_loss < fit_static.train_loss

    # Verify NaN rejection at forecast time too
    y_val_bad = y_val.copy()
    y_val_bad[-1, 0] = np.inf
    with pytest.raises(ValueError, match="Non-finite"):
        forecast_clock_warped_fitted(fit_warped, y_val_bad, horizon=4)
