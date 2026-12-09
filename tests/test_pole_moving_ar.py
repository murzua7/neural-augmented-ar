"""Verification suite for Idea 2: Pole-Moving Schur-Stable AR/VAR + Bubble Budget."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from naar.pole_moving_ar import (
    PoleMovingConfig,
    contract_coupled_rows,
    init_pole_moving_params,
    levinson_durbin_from_pacf,
    pole_moving_forecast,
    pole_moving_forward,
    pole_moving_loss,
    poles_to_ar4_coeffs,
)
from naar.training import TrainConfig, fit_pole_moving, forecast_pole_moving_fitted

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


def _companion_eigs(phis: np.ndarray) -> np.ndarray:
    p = phis.shape[0]
    comp = np.zeros((p, p), dtype=np.float64)
    comp[0, :] = phis
    if p > 1:
        comp[1:, :-1] = np.eye(p - 1, dtype=np.float64)
    return np.linalg.eigvals(comp)


def test_levinson_durbin_schur_stability_and_poles_algebra() -> None:
    rng = np.random.default_rng(101)
    for p in (1, 2, 4, 6):
        for _ in range(25):
            pacf = jnp.asarray(rng.uniform(-0.98, 0.98, size=(p,)), dtype=jnp.float64)
            phis = np.asarray(levinson_durbin_from_pacf(pacf))
            rho = float(np.max(np.abs(_companion_eigs(phis))))
            assert rho < 1.0, f"Levinson-Durbin produced unstable polynomial rho={rho}"

    # Verify exact eigenvalue recovery from poles_to_ar4_coeffs
    for _ in range(20):
        l1 = float(rng.uniform(-0.95, 0.95))
        l2 = float(rng.uniform(-0.95, 0.95))
        rc = float(rng.uniform(0.05, 0.95))
        om = float(rng.uniform(0.1, np.pi - 0.1))
        phis = np.asarray(
            poles_to_ar4_coeffs(jnp.array(l1), jnp.array(l2), jnp.array(rc), jnp.array(om))
        )
        eigs = _companion_eigs(phis)
        expected = np.array([l1, l2, rc * np.exp(1j * om), rc * np.exp(-1j * om)])
        # Sort by (real, imag) to compare multisets
        e_s = np.sort_complex(eigs)
        x_s = np.sort_complex(expected)
        np.testing.assert_allclose(e_s, x_s, atol=1e-12, rtol=1e-12)


def test_bubble_budget_algebraic_invariant_and_non_explosion() -> None:
    cfg = PoleMovingConfig(
        n_vars=2,
        hidden_dim=8,
        neural_active=True,
        escape_active=True,
        cross_active=False,
        r_stable=0.96,
        max_excess=0.16,
        e_max=1.0,
        drain_rate=0.45,
        refill_rate=0.15,
    )
    p = init_pole_moving_params(cfg, jax.random.PRNGKey(5), zero_init_neural=True)
    # Adversarial setting: push base pole near 0.96 AND force u_esc -> 1.0 permanently!
    p_adv = p._replace(
        base_eta1=jnp.full((2,), 3.5, dtype=jnp.float64),
        esc_bias=jnp.full((2,), 30.0, dtype=jnp.float64),
    )
    # Length-4 opening history starts forecast with a full tank E_0 = e_max
    z_hist = jnp.ones((4, 2), dtype=jnp.float64) * 2.0
    out = pole_moving_forecast(p_adv, cfg, z_hist, horizon=60)
    preds = np.asarray(out["preds"])
    lam1 = np.asarray(out["lam1"])
    tank = np.asarray(out["tank"])
    spend = np.asarray(out["spend"])

    assert np.all(np.isfinite(preds))
    # 1. Exact algebraic tank bounds [0, e_max] with ZERO clipping
    assert float(np.min(tank)) >= 0.0
    assert float(np.max(tank)) <= cfg.e_max + 1e-15
    # 2. Dominant pole genuinely crosses unit circle during early bubble steps
    assert float(np.max(np.abs(lam1[:3]))) > 1.02
    # 3. Tank drains geometrically and pole snaps strictly back inside unit circle
    assert float(np.max(tank[-1])) < 1e-10
    assert float(np.max(np.abs(lam1[-1]))) < cfg.r_stable
    assert float(np.sum(spend[:, 0])) <= cfg.e_max + 1e-12
    # 4. Rollout stays bounded and decays rather than exploding
    assert float(np.linalg.norm(preds[-1])) < float(np.linalg.norm(preds[5]))


def test_exact_classical_nesting_and_forward_forecast_parity() -> None:
    cfg_off = PoleMovingConfig(
        n_vars=3, neural_active=False, escape_active=False, cross_active=True
    )
    cfg_on = PoleMovingConfig(
        n_vars=3, neural_active=True, escape_active=False, cross_active=True
    )
    p0 = init_pole_moving_params(cfg_on, jax.random.PRNGKey(9), zero_init_neural=True)

    rng = np.random.default_rng(9)
    z_seq = jnp.asarray(rng.normal(0.0, 1.0, (24, 3)), dtype=jnp.float64)
    out_on = pole_moving_forward(p0, cfg_on, z_seq)
    out_off = pole_moving_forward(p0, cfg_off, z_seq)

    np.testing.assert_allclose(
        np.asarray(out_on["preds"]), np.asarray(out_off["preds"]), atol=1e-14
    )
    np.testing.assert_allclose(
        np.asarray(out_on["lam1"]), np.asarray(out_off["lam1"]), atol=1e-14
    )
    np.testing.assert_allclose(np.asarray(out_on["spend"]), 0.0, atol=1e-15)

    # Forward vs Forecast exact parity with non-zero neural + bubble weights
    cfg_full = PoleMovingConfig(n_vars=3, neural_active=True, escape_active=True, cross_active=True)
    p_nz = init_pole_moving_params(cfg_full, jax.random.PRNGKey(13), zero_init_neural=False)
    p_nz = p_nz._replace(esc_bias=jnp.full((3,), -0.5, dtype=jnp.float64))
    fwd = pole_moving_forward(p_nz, cfg_full, z_seq)
    fc = pole_moving_forecast(p_nz, cfg_full, z_seq[:-1], horizon=1)
    np.testing.assert_allclose(np.asarray(fwd["preds"][-1]), np.asarray(fc["preds"][0]), atol=1e-14)
    np.testing.assert_allclose(np.asarray(fwd["lam1"][-1]), np.asarray(fc["lam1"][0]), atol=1e-14)
    np.testing.assert_allclose(np.asarray(fwd["tank"][-1]), np.asarray(fc["tank"][0]), atol=1e-14)


def test_jax_jit_vmap_boundary_grad_and_central_fd_fidelity() -> None:
    cfg = PoleMovingConfig(
        n_vars=3, hidden_dim=8, neural_active=True, escape_active=True, cross_active=True
    )
    p = init_pole_moving_params(cfg, jax.random.PRNGKey(29), zero_init_neural=False)
    p = p._replace(esc_bias=jnp.full((3,), -0.5, dtype=jnp.float64))

    rng = np.random.default_rng(29)
    z_batch = jnp.asarray(rng.normal(0.0, 1.0, (4, 20, 3)), dtype=jnp.float64)
    mask_batch = jnp.ones((4, 20), dtype=jnp.float64).at[2, 15:].set(0.0)
    z_batch = z_batch.at[2, 15:].set(0.0)

    # 1. jit(vmap) parity
    loss_eager = jnp.stack([pole_moving_loss(p, cfg, z_batch[i], mask_batch[i]) for i in range(4)])
    loss_vmap = jax.jit(jax.vmap(lambda z, m: pole_moving_loss(p, cfg, z, m)))(z_batch, mask_batch)
    np.testing.assert_allclose(
        np.asarray(loss_vmap), np.asarray(loss_eager), atol=1e-12, rtol=1e-12
    )

    # 2. Boundary & zero reverse-mode gradients
    for z_test in (
        jnp.zeros((20, 3), dtype=jnp.float64),
        jnp.full((20, 3), 6.0, dtype=jnp.float64),
        z_batch[2],
    ):
        g_b = jax.grad(
            lambda params, zt=z_test: pole_moving_loss(params, cfg, zt, mask_batch[2])
        )(p)
        assert np.all(np.isfinite(_flatten_params(g_b)))

    # 3. 6-digit central finite-difference gradient check
    z_one = z_batch[0]
    m_one = mask_batch[0]
    loss_fn = jax.jit(lambda params: pole_moving_loss(params, cfg, z_one, m_one))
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
    assert cos >= 0.999999, f"PoleMovingAR FD cosine {cos:.10f} < 0.999999"
    active = np.abs(grad_fd) > 1e-7
    sign_flips = int(np.sum(np.sign(grad_ad[active]) != np.sign(grad_fd[active])))
    assert sign_flips == 0, f"PoleMovingAR FD sign flips: {sign_flips}"


def test_nan_rejection_and_synthetic_pole_shift_recovery() -> None:
    cfg = PoleMovingConfig(n_vars=2, hidden_dim=8, neural_active=True, escape_active=True)
    y_bad = np.ones((24, 2), dtype=np.float64)
    y_bad[3, 0] = np.nan
    with pytest.raises(ValueError, match="Non-finite"):
        fit_pole_moving(y_bad, cfg, TrainConfig(steps=10, n_starts=1))

    # Synthetic state-dependent persistence shift (calm low vs stressed high persistence)
    rng = np.random.default_rng(77)
    t_total = 130
    z = np.zeros((t_total, 2), dtype=np.float64)
    for t in range(4, t_total - 1):
        stress = float(abs(z[t, 0]))
        lam = 0.25 if stress < 1.0 else 0.92
        z[t + 1, 0] = lam * z[t, 0] - 0.15 * z[t - 1, 0] + rng.normal(0.0, 0.5)
        z[t + 1, 1] = 0.65 * z[t, 1] + 0.15 * z[t, 0] + rng.normal(0.0, 0.4)

    tcfg = TrainConfig(steps=160, lr=3e-2, n_starts=2, seed=77)
    cfg_st = PoleMovingConfig(n_vars=2, hidden_dim=8, neural_active=False, escape_active=False)
    cfg_mv = PoleMovingConfig(n_vars=2, hidden_dim=8, neural_active=True, escape_active=True)
    fit_static = fit_pole_moving(z[:100], cfg_st, tcfg)
    fit_moving = fit_pole_moving(z[:100], cfg_mv, tcfg)
    assert fit_moving.train_loss < fit_static.train_loss
    preds, diag = forecast_pole_moving_fitted(fit_moving, z[:100], horizon=8)
    assert preds.shape == (8, 2)
    assert np.all(np.isfinite(diag["lam1"]))


def test_switched_joint_spectral_radius_l1_contraction_under_covid_shock() -> None:
    cfg = PoleMovingConfig(
        n_vars=5, hidden_dim=6, neural_active=True, escape_active=False, cross_active=True
    )
    # Construct worst-case near-Jordan polynomial + huge off-diagonal coupling
    phis_jordan = poles_to_ar4_coeffs(
        jnp.full((5,), 0.96), jnp.full((5,), 0.96), jnp.full((5,), 0.96), jnp.full((5,), 0.05)
    )
    cross_big = jnp.ones((5, 5), dtype=jnp.float64) * 2.0 * (1.0 - jnp.eye(5, dtype=jnp.float64))
    phis_c, cross_c = contract_coupled_rows(phis_jordan, cross_big, cfg)
    row_l1 = np.sum(np.abs(np.asarray(phis_c)), axis=-1) + np.sum(
        np.abs(np.asarray(cross_c)), axis=-1
    )
    assert float(np.max(row_l1)) < cfg.row_l1_cap

    # Alternating -10/+10 sigma shock with wild neural switching must strictly contract!
    p = init_pole_moving_params(cfg, jax.random.PRNGKey(99), zero_init_neural=False)
    p_wild = p._replace(
        net_w_pole=p.net_w_pole * 50.0,
        cross_mat=jnp.ones((5, 5), dtype=jnp.float64) * 5.0,
    )
    z_shock = jnp.array(
        [
            [0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0],
            [-10.0, -10.0, 2.0, 8.0, -2.0],
            [10.0, 10.0, 3.0, 4.0, -2.0],
        ],
        dtype=jnp.float64,
    )
    out = pole_moving_forecast(p_wild, cfg, z_shock, horizon=24)
    preds = np.asarray(out["preds"])
    assert np.all(np.isfinite(preds))
    assert float(np.max(np.abs(preds))) <= 10.0 * cfg.row_l1_cap + 1e-6
    assert float(np.max(np.abs(preds[-1]))) < 5.0
