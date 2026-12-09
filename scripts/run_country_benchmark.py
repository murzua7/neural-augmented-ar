"""Run matched-origin rolling forecasting benchmark for Idea 1 & Idea 2 vs classical AR/BVAR.

Strictly evaluates on public <= 2023Q4 quarterly macroeconomic panels for US, CHL, and BRA
(hard-refuses any cutoff quarter >= 2024Q1).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import jax
import numpy as np

from naar.baselines import (
    MinnesotaBVARConfig,
    ar_forecast,
    bvar_forecast,
    fit_ar,
    fit_minnesota_bvar,
)
from naar.clock_warped_var import ClockWarpedConfig, hurwitz_generator
from naar.data import (
    BENCHMARK_VAR_NAMES,
    CORE_TARGET_NAMES,
    MAX_ALLOWED_QUARTER,
    load_country_panel,
    quarter_index,
)
from naar.evaluation import compare_against_benchmark, score_forecast_window
from naar.pole_moving_ar import PoleMovingConfig
from naar.training import (
    TrainConfig,
    fit_clock_warped,
    fit_pole_moving,
    forecast_clock_warped_fitted,
    forecast_pole_moving_fitted,
    rolling_fit_and_forecast_clock_warped,
    rolling_fit_and_forecast_pole_moving,
)

jax.config.update("jax_enable_x64", True)


def _score_all_windows(
    target_qs: list[tuple[str, ...]],
    preds: np.ndarray,
    actuals: np.ndarray,
) -> dict[str, Any]:
    windows = {
        "building_all": ("2008Q1", "2019Q4", None),
        "crisis_recovery": ("2008Q1", "2014Q4", None),
        "calm_expansion": ("2015Q1", "2019Q4", None),
        "checking_excl_covid": ("2020Q1", "2023Q4", ("2020Q2", "2020Q4")),
        "checking_all": ("2020Q1", "2023Q4", None),
        "full_excl_covid": ("2008Q1", "2023Q4", ("2020Q2", "2020Q4")),
        "full_all": ("2008Q1", "2023Q4", None),
    }
    out: dict[str, Any] = {}
    for name, (lo, hi, exc) in windows.items():
        out[name] = score_forecast_window(
            target_qs,
            preds,
            actuals,
            window_start=lo,
            window_end=hi,
            exclude_window=exc,
        )
    return out


def _compare_all_windows(
    target_qs: list[tuple[str, ...]],
    preds_model: np.ndarray,
    preds_bench: np.ndarray,
    actuals: np.ndarray,
) -> dict[str, Any]:
    windows = {
        "building_all": ("2008Q1", "2019Q4", None),
        "crisis_recovery": ("2008Q1", "2014Q4", None),
        "calm_expansion": ("2015Q1", "2019Q4", None),
        "checking_excl_covid": ("2020Q1", "2023Q4", ("2020Q2", "2020Q4")),
        "checking_all": ("2020Q1", "2023Q4", None),
        "full_excl_covid": ("2008Q1", "2023Q4", ("2020Q2", "2020Q4")),
        "full_all": ("2008Q1", "2023Q4", None),
    }
    return {
        name: compare_against_benchmark(
            target_qs,
            preds_model,
            preds_bench,
            actuals,
            window_start=lo,
            window_end=hi,
            exclude_window=exc,
        )
        for name, (lo, hi, exc) in windows.items()
    }


def run_country(
    country: str,
    *,
    public_dir: Path,
    bra_chl_dir: Path,
    out_path: Path,
    steps: int = 320,
    n_starts: int = 3,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    panel = load_country_panel(
        country,
        public_dir=public_dir,
        bra_chl_dir=bra_chl_dir,
        cutoff_quarter=MAX_ALLOWED_QUARTER,
    )
    horizon = 8
    first_idx = quarter_index("2008Q1")
    min_train_quarters = 16
    n_obs, k = panel.values.shape

    origin_indices = [
        t
        for t in range(min_train_quarters - 1, n_obs - horizon)
        if quarter_index(panel.quarters[t]) >= first_idx
    ]
    n_orig = len(origin_indices)
    origin_qs = tuple(panel.quarters[t] for t in origin_indices)
    target_qs = [
        tuple(panel.quarters[t + h] for h in range(1, horizon + 1)) for t in origin_indices
    ]
    actuals = np.stack([panel.values[t + 1 : t + 1 + horizon] for t in origin_indices], axis=0)

    # Identify frozen-at-2019Q4 cutoff index
    q_2019_idx = quarter_index("2019Q4")
    frz_keep = [i for i, q in enumerate(panel.quarters) if quarter_index(q) <= q_2019_idx]
    frz_end = frz_keep[-1] + 1
    y_frz = panel.values[:frz_end]

    oos_lo = quarter_index("2020Q2")
    oos_hi = quarter_index("2020Q4")

    # 1. Classical baselines: AR(1), AR(4), Minnesota BVAR(4) rolling / COVID-adj / frozen
    bvar_cfg = MinnesotaBVARConfig()
    bvar_frz_model = fit_minnesota_bvar(y_frz, bvar_cfg)
    ar1_frz_model = fit_ar(y_frz, lags=1)

    preds_map: dict[str, np.ndarray] = {
        "ar1_rolling": np.empty((n_orig, horizon, k), dtype=np.float64),
        "ar4_rolling": np.empty((n_orig, horizon, k), dtype=np.float64),
        "bvar4_rolling": np.empty((n_orig, horizon, k), dtype=np.float64),
        "bvar4_covid_adj": np.empty((n_orig, horizon, k), dtype=np.float64),
        "bvar4_frozen_2019": np.empty((n_orig, horizon, k), dtype=np.float64),
        "ar1_frozen_2019": np.empty((n_orig, horizon, k), dtype=np.float64),
    }

    for i, t in enumerate(origin_indices):
        y_tr = panel.values[: t + 1]
        preds_map["ar1_rolling"][i] = ar_forecast(fit_ar(y_tr, lags=1), y_tr, horizon=horizon)
        preds_map["ar4_rolling"][i] = ar_forecast(fit_ar(y_tr, lags=4), y_tr, horizon=horizon)
        preds_map["bvar4_rolling"][i] = bvar_forecast(
            fit_minnesota_bvar(y_tr, bvar_cfg), y_tr, horizon=horizon
        )
        w_cov = np.array(
            [
                0.05 if oos_lo <= quarter_index(panel.quarters[j]) <= oos_hi else 1.0
                for j in range(t + 1)
            ],
            dtype=np.float64,
        )
        preds_map["bvar4_covid_adj"][i] = bvar_forecast(
            fit_minnesota_bvar(y_tr, bvar_cfg, sample_weights=w_cov), y_tr, horizon=horizon
        )
        preds_map["bvar4_frozen_2019"][i] = bvar_forecast(bvar_frz_model, y_tr, horizon=horizon)
        preds_map["ar1_frozen_2019"][i] = ar_forecast(ar1_frz_model, y_tr, horizon=horizon)

    tcfg = TrainConfig(steps=steps, lr=3.0e-2, n_starts=n_starts, seed=20261208)

    # 2. Idea 1: Clock-Warped VAR + exact static nested control
    cw_static_cfg = ClockWarpedConfig(n_vars=k, hidden_dim=6, clock_active=False)
    cw_active_cfg = ClockWarpedConfig(n_vars=k, hidden_dim=6, clock_active=True)

    print(f"[{country}] Running rolling Hurwitz static VAR across {n_orig} origins...")
    preds_map["hurwitz_var_static"], _ = rolling_fit_and_forecast_clock_warped(
        panel.values, origin_indices, cw_static_cfg, tcfg, horizon=horizon
    )
    print(f"[{country}] Running rolling Clock-Warped VAR across {n_orig} origins...")
    preds_map["clock_warped_var"], rolling_cw_dts = rolling_fit_and_forecast_clock_warped(
        panel.values, origin_indices, cw_active_cfg, tcfg, horizon=horizon
    )

    # Frozen-at-2019Q4 Clock-Warped VAR + full-sample <=2023Q4 diagnostic clock curve
    cw_frz_fit = fit_clock_warped(y_frz, cw_active_cfg, tcfg)
    cw_full_fit = fit_clock_warped(panel.values, cw_active_cfg, tcfg)
    preds_cw_frz = np.empty((n_orig, horizon, k), dtype=np.float64)
    for i, t in enumerate(origin_indices):
        preds_cw_frz[i], _ = forecast_clock_warped_fitted(
            cw_frz_fit, panel.values[: t + 1], horizon=horizon
        )
    preds_map["clock_warped_var_frozen_2019"] = preds_cw_frz

    # 3. Idea 2: Pole-Moving Schur-Stable AR/VAR + Bubble Budget + static nested control
    pm_static_cfg = PoleMovingConfig(
        n_vars=k, hidden_dim=6, neural_active=False, escape_active=False, cross_active=True
    )
    pm_uni_cfg = PoleMovingConfig(
        n_vars=k, hidden_dim=6, neural_active=True, escape_active=True, cross_active=False
    )
    pm_var_cfg = PoleMovingConfig(
        n_vars=k, hidden_dim=6, neural_active=True, escape_active=True, cross_active=True
    )

    print(f"[{country}] Running rolling Static Pole VAR across {n_orig} origins...")
    preds_map["pole_var_static"], _ = rolling_fit_and_forecast_pole_moving(
        panel.values, origin_indices, pm_static_cfg, tcfg, horizon=horizon
    )
    print(f"[{country}] Running rolling Pole-Moving Univariate AR across {n_orig} origins...")
    preds_map["pole_moving_ar_uni"], _ = rolling_fit_and_forecast_pole_moving(
        panel.values, origin_indices, pm_uni_cfg, tcfg, horizon=horizon
    )
    print(f"[{country}] Running rolling Pole-Moving VAR + Bubble Budget across {n_orig} origins...")
    preds_map["pole_moving_var"], rolling_pm_lam1 = rolling_fit_and_forecast_pole_moving(
        panel.values, origin_indices, pm_var_cfg, tcfg, horizon=horizon
    )

    # Frozen-at-2019Q4 Pole-Moving VAR + full-sample <=2023Q4 diagnostic pole trajectories
    pm_frz_fit = fit_pole_moving(y_frz, pm_var_cfg, tcfg)
    pm_full_fit = fit_pole_moving(panel.values, pm_var_cfg, tcfg)
    preds_pm_frz = np.empty((n_orig, horizon, k), dtype=np.float64)
    for i, t in enumerate(origin_indices):
        preds_pm_frz[i], _ = forecast_pole_moving_fitted(
            pm_frz_fit, panel.values[: t + 1], horizon=horizon
        )
    preds_map["pole_moving_var_frozen_2019"] = preds_pm_frz

    # Also compute strictly causal real-time clock & pole history across 2008Q1..2023Q4:
    # at each rolling origin t, record the h=1 predicted dt_t and lam1_t from the model fitted <= t!
    causal_rt_quarters = list(origin_qs)
    causal_rt_dt = [float(rolling_cw_dts[i, 0]) for i in range(n_orig)]
    causal_rt_lam1 = rolling_pm_lam1[:, 0, :].tolist()

    # Score every model and compute pairwise comparisons
    scores = {m: _score_all_windows(target_qs, p, actuals) for m, p in preds_map.items()}
    comparisons = {
        "vs_bvar4_rolling": {
            m: _compare_all_windows(target_qs, p, preds_map["bvar4_rolling"], actuals)
            for m, p in preds_map.items()
        },
        "vs_bvar4_frozen_2019": {
            m: _compare_all_windows(target_qs, p, preds_map["bvar4_frozen_2019"], actuals)
            for m, p in preds_map.items()
        },
        "vs_ar1_rolling": {
            m: _compare_all_windows(target_qs, p, preds_map["ar1_rolling"], actuals)
            for m, p in preds_map.items()
        },
        "clock_warped_vs_static_nested": _compare_all_windows(
            target_qs,
            preds_map["clock_warped_var"],
            preds_map["hurwitz_var_static"],
            actuals,
        ),
        "pole_moving_vs_static_nested": _compare_all_windows(
            target_qs,
            preds_map["pole_moving_var"],
            preds_map["pole_var_static"],
            actuals,
        ),
    }

    g_full = np.asarray(hurwitz_generator(cw_full_fit.params, cw_active_cfg))
    g_eigs = np.linalg.eigvals(g_full)
    g_frz = np.asarray(hurwitz_generator(cw_frz_fit.params, cw_active_cfg))
    g_frz_eigs = np.linalg.eigvals(g_frz)

    elapsed = time.perf_counter() - t0
    result = {
        "country": panel.country,
        "cutoff_quarter": panel.cutoff_quarter,
        "panel_start": panel.quarters[0],
        "panel_end": panel.quarters[-1],
        "n_quarters": n_obs,
        "n_origins": n_orig,
        "first_origin": origin_qs[0],
        "last_origin": origin_qs[-1],
        "var_names": list(BENCHMARK_VAR_NAMES),
        "core_targets": list(CORE_TARGET_NAMES),
        "train_config": {"steps": steps, "lr": tcfg.lr, "n_starts": n_starts, "seed": tcfg.seed},
        "elapsed_seconds": elapsed,
        "scores": scores,
        "comparisons": comparisons,
        "diagnostics": {
            "clock_warped_full_2023q4": {
                "quarters": list(panel.quarters[:-1]),
                "dts": cw_full_fit.in_sample_dts.tolist(),
                "generator_eig_real": np.real(g_eigs).tolist(),
                "generator_eig_imag": np.imag(g_eigs).tolist(),
                "max_eig_real": float(np.max(np.real(g_eigs))),
                "train_loss": cw_full_fit.train_loss,
            },
            "clock_warped_frozen_2019q4": {
                "quarters": list(panel.quarters[: frz_end - 1]),
                "dts": cw_frz_fit.in_sample_dts.tolist(),
                "max_eig_real": float(np.max(np.real(g_frz_eigs))),
                "train_loss": cw_frz_fit.train_loss,
            },
            "clock_warped_causal_realtime": {
                "quarters": causal_rt_quarters,
                "dts_h1": causal_rt_dt,
            },
            "pole_moving_full_2023q4": {
                "quarters": list(panel.quarters[3:-1]),
                "lam1": pm_full_fit.in_sample_lam1.tolist(),
                "lam2": pm_full_fit.in_sample_lam2.tolist(),
                "r_c": pm_full_fit.in_sample_rc.tolist(),
                "omega": pm_full_fit.in_sample_omega.tolist(),
                "tank": pm_full_fit.in_sample_tank.tolist(),
                "spend": pm_full_fit.in_sample_spend.tolist(),
                "max_abs_lam1": float(np.max(np.abs(pm_full_fit.in_sample_lam1))),
                "min_tank": float(np.min(pm_full_fit.in_sample_tank)),
                "max_tank": float(np.max(pm_full_fit.in_sample_tank)),
                "train_loss": pm_full_fit.train_loss,
            },
            "pole_moving_causal_realtime": {
                "quarters": causal_rt_quarters,
                "lam1_h1": causal_rt_lam1,
            },
        },
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2, sort_keys=True), encoding="utf-8")
    print(f"[{country}] Completed in {elapsed:.1f}s -> {out_path}")
    for w in ("crisis_recovery", "calm_expansion", "checking_excl_covid", "checking_all"):
        cw_r = comparisons["vs_bvar4_rolling"]["clock_warped_var"][w]["mean_core_rmse_ratio"]
        pm_r = comparisons["vs_bvar4_rolling"]["pole_moving_var"][w]["mean_core_rmse_ratio"]
        ar1_r = comparisons["vs_bvar4_rolling"]["ar1_rolling"][w]["mean_core_rmse_ratio"]
        print(
            f"  [{country}] {w:20s} vs Rolling BVAR4: "
            f"AR1={ar1_r:.4f}x | ClockWarped={cw_r:.4f}x | PoleMovingVAR={pm_r:.4f}x"
        )
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--country", required=True, choices=("US", "CHL", "BRA"))
    parser.add_argument("--public-dir", required=True)
    parser.add_argument("--bra-chl-dir", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--steps", type=int, default=320)
    parser.add_argument("--n-starts", type=int, default=3)
    args = parser.parse_args()

    run_country(
        args.country,
        public_dir=Path(args.public_dir),
        bra_chl_dir=Path(args.bra_chl_dir),
        out_path=Path(args.out),
        steps=args.steps,
        n_starts=args.n_starts,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
