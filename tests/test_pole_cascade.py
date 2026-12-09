"""Unit, common-Lyapunov contraction, FD gradient, nesting, and zero-leakage tests."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from naar.pole_cascade_ar import (
    PoleCascadeConfig,
    cascade_transition,
    fit_batch_pole_cascade,
    forecast_pole_cascade_origins,
    init_pole_cascade_params,
    pole_cascade_forecast,
    pole_cascade_forward,
    pole_cascade_loss,
)
from naar.training import TrainConfig

jax.config.update("jax_enable_x64", True)


def test_pole_cascade_common_lyapunov_contraction_under_adversarial_switching():
    """Verify V(z, u, c, s) contracts strictly by rho < 1 at EVERY step under random switching."""
    r1, r2, rcm = 0.995, 0.88, 0.92
    bu_max, bc_max = 1.0, 1.0
    wu = 2.0 * (bu_max + 1.0) / (1.0 - r1)
    wc = 2.0 * wu * (bc_max + 1.0) / (1.0 - r2)
    rho = max((1.0 + r1) / 2.0, max((1.0 + r2) / 2.0, rcm))
    assert rho < 1.0

    def v_norm(z, u, c, s):
        return max(abs(z), wu * abs(u), wc * float(np.hypot(c, s)))

    rng = np.random.default_rng(2026)
    z, u, c, s = 12.0, -7.5, 4.2, -3.1
    v_prev = v_norm(z, u, c, s)
    for _ in range(200):
        # Adversarial random switching across full pole ranges (phi1 > 1, phi2 < 0 allowed!)
        l1 = float(rng.choice([-r1, r1]))
        l2 = float(rng.choice([-r2, r2]))
        rc = rcm
        om = float(rng.uniform(0.0, np.pi))
        bu = float(rng.choice([-bu_max, bu_max]))
        bc = float(rng.choice([-bc_max, bc_max]))
        zn, un, cn, sn = cascade_transition(
            jnp.array(z),
            jnp.array(u),
            jnp.array(c),
            jnp.array(s),
            jnp.array(l1),
            jnp.array(l2),
            jnp.array(rc),
            jnp.array(om),
            jnp.array(bu),
            jnp.array(bc),
        )
        z, u, c, s = float(zn), float(un), float(cn), float(sn)
        v_now = v_norm(z, u, c, s)
        assert v_now <= rho * v_prev + 1e-12
        v_prev = v_now
    assert v_prev < 0.70 * v_norm(12.0, -7.5, 4.2, -3.1)


def test_pole_cascade_exact_nesting_and_fd_gradients():
    """Verify exact static nesting, central FD gradient fidelity, and zero future leakage."""
    rng = np.random.default_rng(303)
    z = jnp.asarray(rng.standard_normal(40), dtype=jnp.float64)
    mask = jnp.ones((40,), dtype=jnp.float64)

    cfg_on = PoleCascadeConfig(hidden_dim=6, neural_active=True, escape_active=False)
    cfg_off = PoleCascadeConfig(hidden_dim=6, neural_active=False, escape_active=False)
    p_zero = init_pole_cascade_params(cfg_on, jax.random.PRNGKey(5), zero_init_neural=True)

    f_on = pole_cascade_forward(p_zero, cfg_on, z)
    f_off = pole_cascade_forward(p_zero, cfg_off, z)
    assert np.max(np.abs(np.asarray(f_on["preds"] - f_off["preds"]))) == 0.0

    fc_on = pole_cascade_forecast(p_zero, cfg_on, z, horizon=6)
    fc_off = pole_cascade_forecast(p_zero, cfg_off, z, horizon=6)
    assert np.max(np.abs(np.asarray(fc_on["preds"] - fc_off["preds"]))) == 0.0

    # Central FD check with active neural + escape
    cfg_full = PoleCascadeConfig(hidden_dim=6, neural_active=True, escape_active=True)
    p_rand = init_pole_cascade_params(cfg_full, jax.random.PRNGKey(9), zero_init_neural=False)
    grads = jax.grad(lambda p: pole_cascade_loss(p, cfg_full, z, mask, rollout_stride=2))(p_rand)
    flat_g = np.concatenate([np.asarray(x).reshape(-1) for x in jax.tree_util.tree_leaves(grads)])
    assert np.all(np.isfinite(flat_g))

    leaves, treedef = jax.tree_util.tree_flatten(p_rand)
    flat_p = np.concatenate([np.asarray(x).reshape(-1) for x in leaves])
    shapes = [x.shape for x in leaves]
    sizes = [x.size for x in leaves]

    def unflatten(vec: np.ndarray):
        out = []
        off = 0
        for s_sh, sz in zip(shapes, sizes, strict=True):
            out.append(jnp.asarray(vec[off : off + sz].reshape(s_sh), dtype=jnp.float64))
            off += sz
        return jax.tree_util.tree_unflatten(treedef, out)

    eps = 1e-6
    fd = np.zeros_like(flat_p)
    for i in range(flat_p.size):
        vp = flat_p.copy()
        vm = flat_p.copy()
        vp[i] += eps
        vm[i] -= eps
        fp = float(pole_cascade_loss(unflatten(vp), cfg_full, z, mask, rollout_stride=2))
        fm = float(pole_cascade_loss(unflatten(vm), cfg_full, z, mask, rollout_stride=2))
        fd[i] = (fp - fm) / (2.0 * eps)

    cos_sim = float(np.dot(flat_g, fd) / (np.linalg.norm(flat_g) * np.linalg.norm(fd)))
    assert cos_sim > 0.999999

    # Zero future leakage under +1e6 suffix corruption
    mask_half = jnp.concatenate([jnp.ones((24,)), jnp.zeros((16,))])
    z_corrupt = z.at[24:].set(1e6)
    l1 = float(pole_cascade_loss(p_rand, cfg_full, z, mask_half, rollout_stride=2))
    l2 = float(pole_cascade_loss(p_rand, cfg_full, z_corrupt, mask_half, rollout_stride=2))
    assert abs(l1 - l2) == 0.0

    # Batched vmap fit smoke check on AR(2) momentum series (phi1 = 1.35 > 1, phi2 = -0.40)
    y_mom = np.zeros(160, dtype=np.float64)
    for t in range(2, 160):
        y_mom[t] = 1.35 * y_mom[t - 1] - 0.40 * y_mom[t - 2] + 0.3 * rng.standard_normal()
    tcfg = TrainConfig(steps=120, lr=3.0e-2, n_starts=2, seed=11)
    p_fit, mu, sd, losses = fit_batch_pole_cascade([y_mom[:130]], cfg_full, tcfg)
    assert np.all(np.isfinite(losses))
    p0 = jax.tree_util.tree_map(lambda a: a[0], p_fit)
    preds, diag = forecast_pole_cascade_origins(
        p0,
        cfg_full,
        float(mu[0]),
        float(sd[0]),
        y_mom,
        [129, 135],
        horizon=6,
        was_differenced=False,
    )
    assert preds.shape == (2, 6)
    assert np.all(np.isfinite(preds))
    assert 0.0 <= diag["path_min_tank"] <= 1.0
