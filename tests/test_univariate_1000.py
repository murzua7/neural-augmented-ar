"""Unit, gradient, stability, zero-leakage, and bubble-recovery tests for univariate_fast."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.linalg import expm as scipy_expm

from naar.pole_moving_ar import PoleMovingConfig, pole_moving_loss
from naar.training import TrainConfig
from naar.univariate_fast import (
    ClockWarpedAR2DConfig,
    clock_ar2d_forecast,
    clock_ar2d_forward,
    clock_ar2d_loss,
    decide_causal_differencing,
    expm_2x2,
    fit_batch_clock_ar2d,
    fit_batch_pole_moving_1d,
    forecast_clock_ar2d_origins,
    forecast_pole_1d_origins,
    hurwitz_generator_2x2,
    init_clock_ar2d_params,
)

jax.config.update("jax_enable_x64", True)


def test_expm_2x2_accuracy_and_smooth_grad_at_jordan_boundary():
    """expm_2x2 matches scipy.linalg.expm across real, complex, and defective (delta=0) cases."""
    cases = [
        np.array([[-1.2, 0.3], [0.2, -0.5]]),  # real distinct eigenvalues (delta > 0)
        np.array([[-0.4, 1.5], [-1.5, -0.4]]),  # complex conjugate eigenvalues (delta < 0)
        np.array([[-0.8, 1.0], [0.0, -0.8]]),  # exact Jordan block (delta == 0)
        np.array([[-0.8, 1e-6], [1e-6, -0.8]]),  # tiny positive delta near boundary
        np.array([[-0.8, 1e-6], [-1e-6, -0.8]]),  # tiny negative delta near boundary
        np.array([[-100.0, 5.0], [0.0, -90.0]]),  # extreme stiff Hurwitz (no overflow!)
    ]
    for mat in cases:
        got = np.asarray(expm_2x2(jnp.asarray(mat, dtype=jnp.float64)))
        ref = scipy_expm(mat)
        assert np.all(np.isfinite(got))
        assert np.max(np.abs(got - ref)) < 1e-12

    # Reverse-mode jax.grad at exact delta == 0 (defective Jordan block) and zero matrix
    for mat in [
        np.array([[-0.8, 1.0], [0.0, -0.8]]),
        np.zeros((2, 2), dtype=np.float64),
    ]:
        a_j = jnp.asarray(mat, dtype=jnp.float64)
        g = jax.grad(lambda x: jnp.sum(expm_2x2(x) ** 2))(a_j)
        assert bool(jnp.all(jnp.isfinite(g)))
        # Verify against central finite differences
        eps = 1e-6
        fd = np.zeros((2, 2), dtype=np.float64)
        for r in range(2):
            for c in range(2):
                e = np.zeros((2, 2), dtype=np.float64)
                e[r, c] = eps
                fp = float(jnp.sum(expm_2x2(jnp.asarray(mat + e)) ** 2))
                fm = float(jnp.sum(expm_2x2(jnp.asarray(mat - e)) ** 2))
                fd[r, c] = (fp - fm) / (2.0 * eps)
        assert np.max(np.abs(np.asarray(g) - fd)) < 1e-7


def test_clock_ar2d_exact_nesting_and_hurwitz_stability():
    """Zero-initialized clock matches static twin bit-for-bit, and G is strictly Hurwitz."""
    rng = np.random.default_rng(101)
    z = jnp.asarray(rng.standard_normal(48), dtype=jnp.float64)
    mask = jnp.ones((48,), dtype=jnp.float64)

    cfg_on = ClockWarpedAR2DConfig(hidden_dim=6, clock_active=True)
    cfg_off = ClockWarpedAR2DConfig(hidden_dim=6, clock_active=False)
    params = init_clock_ar2d_params(cfg_on, jax.random.PRNGKey(7), zero_init_clock=True)

    g_mat = np.asarray(hurwitz_generator_2x2(params, cfg_on))
    eigs = np.linalg.eigvals(g_mat)
    assert np.all(np.real(eigs) < 0.0)
    assert np.linalg.norm(g_mat, "fro") < cfg_on.max_gen_norm

    p_on, dt_on, ldt_on = clock_ar2d_forward(params, cfg_on, z)
    p_off, dt_off, ldt_off = clock_ar2d_forward(params, cfg_off, z)
    assert np.max(np.abs(np.asarray(dt_on) - 1.0)) == 0.0
    assert np.max(np.abs(np.asarray(ldt_on))) == 0.0
    assert np.max(np.abs(np.asarray(p_on - p_off))) == 0.0
    assert np.max(np.abs(np.asarray(dt_off) - 1.0)) == 0.0

    # Zero-initialized loss and multi-step forecast also match static twin identically
    l_on = float(clock_ar2d_loss(params, cfg_on, z, mask))
    l_off = float(clock_ar2d_loss(params, cfg_off, z, mask))
    assert abs(l_on - l_off) < 1e-14

    f_on, fdt_on = clock_ar2d_forecast(params, cfg_on, z, horizon=6)
    f_off, fdt_off = clock_ar2d_forecast(params, cfg_off, z, horizon=6)
    assert np.max(np.abs(np.asarray(f_on - f_off))) == 0.0
    assert np.max(np.abs(np.asarray(fdt_on) - 1.0)) == 0.0
    assert np.max(np.abs(np.asarray(fdt_off) - 1.0)) == 0.0


def test_clock_ar2d_grad_fd_and_vmap_zero_leakage():
    """Verify reverse-mode JAX gradients against central FD and zero future leakage."""
    rng = np.random.default_rng(202)
    z_np = rng.standard_normal(36)
    z = jnp.asarray(z_np, dtype=jnp.float64)
    mask = jnp.ones((36,), dtype=jnp.float64)

    cfg = ClockWarpedAR2DConfig(hidden_dim=6, clock_active=True)
    params = init_clock_ar2d_params(cfg, jax.random.PRNGKey(13), zero_init_clock=False)

    grads = jax.grad(lambda p: clock_ar2d_loss(p, cfg, z, mask, rollout_stride=2))(params)
    flat_g = np.concatenate([np.asarray(x).reshape(-1) for x in jax.tree_util.tree_leaves(grads)])
    assert np.all(np.isfinite(flat_g))

    # Central FD check on every parameter
    leaves, treedef = jax.tree_util.tree_flatten(params)
    flat_p = np.concatenate([np.asarray(x).reshape(-1) for x in leaves])
    shapes = [x.shape for x in leaves]
    sizes = [x.size for x in leaves]

    def unflatten(vec: np.ndarray):
        out = []
        off = 0
        for s, sz in zip(shapes, sizes, strict=True):
            out.append(jnp.asarray(vec[off : off + sz].reshape(s), dtype=jnp.float64))
            off += sz
        return jax.tree_util.tree_unflatten(treedef, out)

    eps = 1e-6
    fd = np.zeros_like(flat_p)
    for i in range(flat_p.size):
        vp = flat_p.copy()
        vm = flat_p.copy()
        vp[i] += eps
        vm[i] -= eps
        fp = float(clock_ar2d_loss(unflatten(vp), cfg, z, mask, rollout_stride=2))
        fm = float(clock_ar2d_loss(unflatten(vm), cfg, z, mask, rollout_stride=2))
        fd[i] = (fp - fm) / (2.0 * eps)

    cos_sim = float(np.dot(flat_g, fd) / (np.linalg.norm(flat_g) * np.linalg.norm(fd)))
    assert cos_sim > 0.999999

    # Zero future leakage under masking: corrupting masked suffix by +1e6 changes loss & grad by 0
    mask_half = jnp.concatenate([jnp.ones((24,)), jnp.zeros((12,))])
    z_corrupt = z.at[24:].set(1e6)
    l1 = float(clock_ar2d_loss(params, cfg, z, mask_half, rollout_stride=2))
    l2 = float(clock_ar2d_loss(params, cfg, z_corrupt, mask_half, rollout_stride=2))
    assert abs(l1 - l2) == 0.0

    g1 = jax.grad(lambda p: clock_ar2d_loss(p, cfg, z, mask_half, rollout_stride=2))(params)
    g2 = jax.grad(lambda p: clock_ar2d_loss(p, cfg, z_corrupt, mask_half, rollout_stride=2))(params)
    max_gdiff = max(
        float(jnp.max(jnp.abs(a - b)))
        for a, b in zip(jax.tree_util.tree_leaves(g1), jax.tree_util.tree_leaves(g2), strict=True)
    )
    assert max_gdiff == 0.0

    # vmap parity across a batch of 3 series
    z_b = jnp.stack([z, z * 0.5, -z], axis=0)
    m_b = jnp.stack([mask, mask_half, mask], axis=0)
    vmap_fn = jax.jit(jax.vmap(lambda zs, ms: clock_ar2d_loss(params, cfg, zs, ms)))
    batched = np.asarray(vmap_fn(z_b, m_b))
    for i in range(3):
        single = float(clock_ar2d_loss(params, cfg, z_b[i], m_b[i]))
        assert abs(batched[i] - single) < 1e-12


def test_batched_fit_and_synthetic_bubble_escape_activation():
    """Verify batched vmap training works and escape gate activates on synthetic bubbles."""
    rng = np.random.default_rng(777)
    # Build 2 synthetic series: one calm AR(1), one with recurrent transient explosive bubbles
    n = 260
    y_calm = np.zeros(n, dtype=np.float64)
    y_bub = np.zeros(n, dtype=np.float64)
    in_bubble = 0
    for t in range(1, n):
        y_calm[t] = 0.72 * y_calm[t - 1] + 0.4 * rng.standard_normal()
        if in_bubble > 0:
            y_bub[t] = 1.07 * y_bub[t - 1] + 0.12 * rng.standard_normal()
            in_bubble -= 1
            if in_bubble == 0:
                y_bub[t] *= 0.35  # crash snap-back
        else:
            y_bub[t] = 0.65 * y_bub[t - 1] + 0.45 * rng.standard_normal()
            if y_bub[t] > 1.25 and t < n - 20:
                in_bubble = 6

    tcfg = TrainConfig(steps=180, lr=4.0e-2, n_starts=2, seed=42)
    cw_cfg = ClockWarpedAR2DConfig(hidden_dim=6, clock_active=True)
    p_cw, mu_cw, sd_cw, l_cw = fit_batch_clock_ar2d([y_calm[:220], y_bub[:220]], cw_cfg, tcfg)
    assert np.all(np.isfinite(l_cw))
    p0_cw = jax.tree_util.tree_map(lambda a: a[0], p_cw)
    preds_cw, diag_cw = forecast_clock_ar2d_origins(
        p0_cw,
        cw_cfg,
        float(mu_cw[0]),
        float(sd_cw[0]),
        y_calm,
        [219, 225, 230],
        horizon=6,
        was_differenced=False,
    )
    assert preds_cw.shape == (3, 6)
    assert np.all(np.isfinite(preds_cw))
    assert diag_cw["dt_min"] > 0.0

    pm_cfg = PoleMovingConfig(
        n_vars=1,
        hidden_dim=8,
        neural_active=True,
        escape_active=True,
        cross_active=False,
        contract_rows=True,
        esc_bias_init=-2.2,
    )
    p_pm, mu_pm, sd_pm, l_pm = fit_batch_pole_moving_1d(
        [y_calm[:220], y_bub[:220]], pm_cfg, tcfg
    )
    assert np.all(np.isfinite(l_pm))
    p1_pm = jax.tree_util.tree_map(lambda a: a[1], p_pm)
    preds_pm, diag_pm = forecast_pole_1d_origins(
        p1_pm,
        pm_cfg,
        float(mu_pm[1]),
        float(sd_pm[1]),
        y_bub,
        [219, 225, 230],
        horizon=6,
        was_differenced=False,
    )
    assert preds_pm.shape == (3, 6)
    assert np.all(np.isfinite(preds_pm))
    # Verify tank invariant and finite non-exploding rollout
    assert 0.0 <= diag_pm["path_min_tank"] <= 1.0
    assert diag_pm["path_max_abs_lam1"] <= pm_cfg.r_stable + pm_cfg.max_excess + 1e-9
    # Verify bubble series actually exercises escape spend (> 0)
    assert diag_pm["path_mean_spend"] > 0.0


def test_pole_uncontracted_ablation_flag_and_stationarity_check():
    """Verify contract_rows=False toggles cleanly and causal differencing distinguishes drift."""
    rng = np.random.default_rng(55)
    rw = np.cumsum(rng.standard_normal(120)) + np.linspace(0.0, 30.0, 120)
    stat = np.zeros(120)
    for t in range(1, 120):
        stat[t] = 0.6 * stat[t - 1] + rng.standard_normal()
    assert decide_causal_differencing(rw) is True
    assert decide_causal_differencing(stat) is False

    # Reject NaN loudly
    rw_nan = rw.copy()
    rw_nan[10] = np.nan
    with pytest.raises(ValueError, match="Non-finite"):
        decide_causal_differencing(rw_nan)

    # Confirm uncontracted flag runs cleanly with finite gradients
    cfg_u = PoleMovingConfig(
        n_vars=1,
        hidden_dim=6,
        neural_active=True,
        escape_active=False,
        cross_active=False,
        r_stable=0.94,
        r_secondary=0.94,
        r_cycle=0.94,
        contract_rows=False,
    )
    z = jnp.asarray(stat[:40, None], dtype=jnp.float64)
    m = jnp.ones((40,), dtype=jnp.float64)
    from naar.pole_moving_ar import init_pole_moving_params

    p0 = init_pole_moving_params(cfg_u, jax.random.PRNGKey(3), zero_init_neural=False)
    g = jax.grad(lambda p: pole_moving_loss(p, cfg_u, z, m))(p0)
    assert all(bool(jnp.all(jnp.isfinite(x))) for x in jax.tree_util.tree_leaves(g))


def test_euclidean_dissipative_hurwitz_strict_l2_contraction():
    """Verify Q=I Euclidean-dissipative generator yields ||expm(G*dt)||_2 < 1 for all dt > 0."""
    cfg = ClockWarpedAR2DConfig(hidden_dim=6, clock_active=True, euclidean_dissipative=True)
    rng = np.random.default_rng(909)
    for trial in range(40):
        p = init_clock_ar2d_params(cfg, jax.random.PRNGKey(trial), zero_init_clock=False)
        p_ext = p._replace(
            m_mat=jnp.asarray(rng.normal(0.0, 4.0, (2, 2)), dtype=jnp.float64),
            w_mat=jnp.asarray(rng.normal(0.0, 4.0, (2, 2)), dtype=jnp.float64),
        )
        g = hurwitz_generator_2x2(p_ext, cfg)
        for dt in (0.1, 1.0, 2.5):
            e_mat = np.asarray(expm_2x2(g * dt))
            s_max = float(np.linalg.svd(e_mat, compute_uv=False)[0])
            assert s_max < 1.0, f"Expected strict L2 contraction, got {s_max}"
