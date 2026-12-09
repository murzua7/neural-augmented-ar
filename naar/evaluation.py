"""Rolling multi-horizon evaluation, regime splits, and Diebold-Mariano HAC tests.

Standard quarterly macroeconomic rolling evaluation protocol:
- 4 core scored target variables (`real_gdp_growth`, `consumption_growth`,
  `cpi_inflation`, `unemployment_rate`) across horizons `h = 1..8`.
- Regime breakdown: Crisis & Recovery (`2008Q1-2014Q4`), Calm Expansion
  (`2015Q1-2019Q4`), and Checking (`2020Q1-2023Q4`) reported BOTH excluding
  out-of-scope lockdown quarters (`2020Q2-2020Q4`) and including all quarters.
- Loud rejection of any NaN/Inf prediction or actual value.
"""

from __future__ import annotations

from math import erfc, sqrt
from typing import Any

import numpy as np

from naar.data import BENCHMARK_VAR_NAMES, CORE_TARGET_NAMES, quarter_index, reject_non_finite


def diebold_mariano_hac(
    err_model: np.ndarray,
    err_bench: np.ndarray,
    *,
    max_lag: int = 4,
) -> dict[str, float]:
    """Two-sided Diebold-Mariano (1995) squared-error test with Newey-West Bartlett HAC SE.

    Negative `mean_loss_diff` and negative `dm_stat` favor `err_model` over `err_bench`.
    """
    e1 = reject_non_finite(err_model, "dm.err_model").reshape(-1)
    e2 = reject_non_finite(err_bench, "dm.err_bench").reshape(-1)
    if e1.shape != e2.shape or e1.size < 4:
        raise ValueError(
            f"DM test requires matching arrays of size >= 4, got {e1.shape}, {e2.shape}."
        )
    d = e1 * e1 - e2 * e2
    n = d.size
    d_bar = float(np.mean(d))
    dc = d - d_bar
    var_lr = float(np.dot(dc, dc) / n)
    for lag in range(1, min(max_lag, n - 1) + 1):
        w = 1.0 - lag / (max_lag + 1.0)
        gamma_l = float(np.dot(dc[lag:], dc[:-lag]) / n)
        var_lr += 2.0 * w * gamma_l
    se = sqrt(max(var_lr, 1e-30) / n)
    dm_stat = float(d_bar / se) if se > 0.0 else 0.0
    p_val = float(erfc(abs(dm_stat) / sqrt(2.0)))
    return {
        "n_obs": float(n),
        "mean_loss_diff": d_bar,
        "dm_stat": dm_stat,
        "p_value": p_val,
    }


def score_forecast_window(
    target_quarters: list[tuple[str, ...]],
    predictions: np.ndarray,
    actuals: np.ndarray,
    *,
    window_start: str,
    window_end: str,
    exclude_window: tuple[str, str] | None = None,
    var_names: tuple[str, ...] = BENCHMARK_VAR_NAMES,
    core_vars: tuple[str, ...] = CORE_TARGET_NAMES,
    horizons: tuple[int, ...] = (1, 2, 3, 4, 5, 6, 7, 8),
) -> dict[str, Any]:
    """Score `[N_orig, H, K]` forecasts over all `(origin, h)` cells inside the target window."""
    preds = reject_non_finite(predictions, "score.predictions")
    acts = reject_non_finite(actuals, "score.actuals")
    if preds.shape != acts.shape or preds.ndim != 3:
        raise ValueError(f"Shape mismatch: {preds.shape} vs {acts.shape}.")
    n_orig, n_h, n_k = preds.shape
    if n_orig != len(target_quarters) or n_h != len(horizons) or n_k != len(var_names):
        raise ValueError("Metadata length mismatch with prediction array dimensions.")

    lo = quarter_index(window_start)
    hi = quarter_index(window_end)
    ex_lo = quarter_index(exclude_window[0]) if exclude_window is not None else 10**9
    ex_hi = quarter_index(exclude_window[1]) if exclude_window is not None else -1

    mask = np.zeros((n_orig, n_h), dtype=bool)
    for i in range(n_orig):
        for h_idx in range(n_h):
            qi = quarter_index(target_quarters[i][h_idx])
            if lo <= qi <= hi and not (ex_lo <= qi <= ex_hi):
                mask[i, h_idx] = True

    n_cells = int(np.sum(mask))
    if n_cells == 0:
        raise ValueError(f"Zero target cells fell inside {window_start}..{window_end}.")

    by_var: dict[str, Any] = {}
    for k_idx, vname in enumerate(var_names):
        err = (preds[:, :, k_idx] - acts[:, :, k_idx])[mask]
        rmse = float(np.sqrt(np.mean(err * err)))
        mae = float(np.mean(np.abs(err)))
        by_h: dict[str, float] = {}
        for h_idx, h_val in enumerate(horizons):
            m_h = mask[:, h_idx]
            if np.any(m_h):
                eh = (preds[:, h_idx, k_idx] - acts[:, h_idx, k_idx])[m_h]
                by_h[f"h{h_val}"] = float(np.sqrt(np.mean(eh * eh)))
        by_var[vname] = {"rmse": rmse, "mae": mae, "rmse_by_horizon": by_h}

    return {
        "window": f"{window_start}..{window_end}",
        "excluded": f"{exclude_window[0]}..{exclude_window[1]}" if exclude_window else None,
        "n_cells": n_cells,
        "core_vars": list(core_vars),
        "by_variable": by_var,
    }


def compare_against_benchmark(
    target_quarters: list[tuple[str, ...]],
    preds_model: np.ndarray,
    preds_bench: np.ndarray,
    actuals: np.ndarray,
    *,
    window_start: str,
    window_end: str,
    exclude_window: tuple[str, str] | None = None,
    var_names: tuple[str, ...] = BENCHMARK_VAR_NAMES,
    core_vars: tuple[str, ...] = CORE_TARGET_NAMES,
) -> dict[str, Any]:
    """Compute per-variable RMSE ratios, mean 4-target ratio, and Diebold-Mariano HAC tests."""
    p_m = reject_non_finite(preds_model, "cmp.preds_model")
    p_b = reject_non_finite(preds_bench, "cmp.preds_bench")
    acts = reject_non_finite(actuals, "cmp.actuals")
    n_orig, n_h, _ = p_m.shape

    lo = quarter_index(window_start)
    hi = quarter_index(window_end)
    ex_lo = quarter_index(exclude_window[0]) if exclude_window is not None else 10**9
    ex_hi = quarter_index(exclude_window[1]) if exclude_window is not None else -1

    mask = np.zeros((n_orig, n_h), dtype=bool)
    for i in range(n_orig):
        for h_idx in range(n_h):
            qi = quarter_index(target_quarters[i][h_idx])
            if lo <= qi <= hi and not (ex_lo <= qi <= ex_hi):
                mask[i, h_idx] = True

    ratios: dict[str, float] = {}
    dm_tests: dict[str, dict[str, float]] = {}
    for k_idx, vname in enumerate(var_names):
        if vname not in core_vars:
            continue
        em = (p_m[:, :, k_idx] - acts[:, :, k_idx])[mask]
        eb = (p_b[:, :, k_idx] - acts[:, :, k_idx])[mask]
        rm = float(np.sqrt(np.mean(em * em)))
        rb = float(np.sqrt(np.mean(eb * eb)))
        ratios[vname] = float(rm / max(rb, 1e-12))
        if em.size >= 4:
            dm_tests[vname] = diebold_mariano_hac(em, eb)

    return {
        "n_cells": int(np.sum(mask)),
        "mean_core_rmse_ratio": float(np.mean(list(ratios.values()))),
        "rmse_ratio_by_variable": ratios,
        "dm_by_variable": dm_tests,
    }
