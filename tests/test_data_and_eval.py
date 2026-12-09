"""Data custody, zero-future-leakage, baseline, and evaluation scoring tests."""

from __future__ import annotations

import numpy as np
import pytest

from naar.baselines import (
    MinnesotaBVARConfig,
    ar_forecast,
    bvar_forecast,
    fit_ar,
    fit_minnesota_bvar,
)
from naar.clock_warped_var import ClockWarpedConfig
from naar.data import enforce_cutoff, load_country_panel, quarter_index
from naar.evaluation import (
    compare_against_benchmark,
    diebold_mariano_hac,
    score_forecast_window,
)
from naar.pole_moving_ar import PoleMovingConfig
from naar.training import (
    TrainConfig,
    rolling_fit_and_forecast_clock_warped,
    rolling_fit_and_forecast_pole_moving,
)


def test_hard_locked_cutoff_refusal() -> None:
    assert enforce_cutoff("2023Q4") == quarter_index("2023Q4")
    for forbidden in ("2024Q1", "2024Q4", "2025Q4"):
        with pytest.raises(ValueError, match="locked post-sample"):
            enforce_cutoff(forbidden)
        with pytest.raises(ValueError, match="locked post-sample"):
            load_country_panel("US", public_dir="/nonexistent", cutoff_quarter=forbidden)


def test_zero_future_leakage_million_corruption_both_models() -> None:
    rng = np.random.default_rng(2026)
    y_clean = rng.normal(0.0, 0.02, size=(34, 5))
    y_corrupt = y_clean.copy()
    # Corrupt every observation strictly after origin index 20 by +1e6
    origins = [18, 20]
    y_corrupt[21:, :] += 1.0e6

    tcfg = TrainConfig(steps=25, lr=2e-2, n_starts=2, seed=11)

    cw_cfg = ClockWarpedConfig(n_vars=5, hidden_dim=8, clock_active=True)
    p_cw_clean, dt_cw_clean = rolling_fit_and_forecast_clock_warped(
        y_clean, origins, cw_cfg, tcfg, horizon=4
    )
    p_cw_corr, dt_cw_corr = rolling_fit_and_forecast_clock_warped(
        y_corrupt, origins, cw_cfg, tcfg, horizon=4
    )
    np.testing.assert_allclose(p_cw_clean, p_cw_corr, atol=0.0, rtol=0.0)
    np.testing.assert_allclose(dt_cw_clean, dt_cw_corr, atol=0.0, rtol=0.0)

    pm_cfg = PoleMovingConfig(n_vars=5, hidden_dim=8, neural_active=True, escape_active=True)
    p_pm_clean, l1_pm_clean = rolling_fit_and_forecast_pole_moving(
        y_clean, origins, pm_cfg, tcfg, horizon=4
    )
    p_pm_corr, l1_pm_corr = rolling_fit_and_forecast_pole_moving(
        y_corrupt, origins, pm_cfg, tcfg, horizon=4
    )
    np.testing.assert_allclose(p_pm_clean, p_pm_corr, atol=0.0, rtol=0.0)
    np.testing.assert_allclose(l1_pm_clean, l1_pm_corr, atol=0.0, rtol=0.0)

    # Cross-batch check inside vmap: corrupt row 19 (seen by origin 20, future for origin 18)
    y_mid_corrupt = y_clean.copy()
    y_mid_corrupt[19:, :] += 1.0e6
    p_cw_mid, _ = rolling_fit_and_forecast_clock_warped(
        y_mid_corrupt, origins, cw_cfg, tcfg, horizon=4
    )
    p_pm_mid, _ = rolling_fit_and_forecast_pole_moving(
        y_mid_corrupt, origins, pm_cfg, tcfg, horizon=4
    )
    np.testing.assert_allclose(p_cw_clean[0], p_cw_mid[0], atol=0.0, rtol=0.0)
    np.testing.assert_allclose(p_pm_clean[0], p_pm_mid[0], atol=0.0, rtol=0.0)


def test_baselines_and_scoring_nan_rejection() -> None:
    rng = np.random.default_rng(33)
    y = rng.normal(0.0, 0.03, size=(40, 5))
    bvar = fit_minnesota_bvar(y, MinnesotaBVARConfig())
    p_bvar = bvar_forecast(bvar, y, horizon=8)
    assert p_bvar.shape == (8, 5) and np.all(np.isfinite(p_bvar))

    ar1 = fit_ar(y, lags=1)
    p_ar1 = ar_forecast(ar1, y, horizon=8)
    assert p_ar1.shape == (8, 5) and np.all(np.isfinite(p_ar1))

    # Scoring & dual-scope exclusion check
    target_qs = [
        ("2020Q1", "2020Q2", "2020Q3", "2020Q4", "2021Q1", "2021Q2", "2021Q3", "2021Q4"),
        ("2020Q2", "2020Q3", "2020Q4", "2021Q1", "2021Q2", "2021Q3", "2021Q4", "2022Q1"),
    ]
    preds = rng.normal(0.0, 0.01, size=(2, 8, 5))
    acts = rng.normal(0.0, 0.01, size=(2, 8, 5))
    s_all = score_forecast_window(
        target_qs, preds, acts, window_start="2020Q1", window_end="2023Q4"
    )
    s_ex = score_forecast_window(
        target_qs,
        preds,
        acts,
        window_start="2020Q1",
        window_end="2023Q4",
        exclude_window=("2020Q2", "2020Q4"),
    )
    assert s_all["n_cells"] == 16
    assert s_ex["n_cells"] == 10

    cmp = compare_against_benchmark(
        target_qs, preds, preds * 1.1, acts, window_start="2020Q1", window_end="2023Q4"
    )
    assert np.isfinite(cmp["mean_core_rmse_ratio"])

    # Loud NaN rejection on every scorer and gate
    preds_nan = preds.copy()
    preds_nan[0, 0, 0] = np.nan
    with pytest.raises(ValueError, match="Non-finite"):
        score_forecast_window(
            target_qs, preds_nan, acts, window_start="2020Q1", window_end="2023Q4"
        )
    with pytest.raises(ValueError, match="Non-finite"):
        diebold_mariano_hac(preds_nan[:, :, 0], acts[:, :, 0])
