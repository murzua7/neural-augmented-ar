"""Run the exact static univariate control (`pole_ar_uni_static`) on US, CHL, and BRA.

Resolves the key confound in v2: whether `pole_moving_ar_uni`'s win over Rolling
Minnesota BVAR(4) comes from moving poles or from univariate parsimony + Huber loss +
multi-step training + Lean-verified l1-row contraction.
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
from naar.data import MAX_ALLOWED_QUARTER, load_country_panel, quarter_index
from naar.evaluation import compare_against_benchmark, score_forecast_window
from naar.pole_moving_ar import PoleMovingConfig
from naar.training import TrainConfig, rolling_fit_and_forecast_pole_moving

jax.config.update("jax_enable_x64", True)

WINDOWS = {
    "building_all": ("2008Q1", "2019Q4", None),
    "crisis_recovery": ("2008Q1", "2014Q4", None),
    "calm_expansion": ("2015Q1", "2019Q4", None),
    "checking_excl_covid": ("2020Q1", "2023Q4", ("2020Q2", "2020Q4")),
    "checking_all": ("2020Q1", "2023Q4", None),
    "full_excl_covid": ("2008Q1", "2023Q4", ("2020Q2", "2020Q4")),
    "full_all": ("2008Q1", "2023Q4", None),
}


def _score_windows(target_qs: list[tuple[str, ...]], preds: np.ndarray, actuals: np.ndarray):
    return {
        name: score_forecast_window(
            target_qs,
            preds,
            actuals,
            window_start=lo,
            window_end=hi,
            exclude_window=exc,
        )
        for name, (lo, hi, exc) in WINDOWS.items()
    }


def _compare_windows(
    target_qs: list[tuple[str, ...]],
    preds_m: np.ndarray,
    preds_b: np.ndarray,
    actuals: np.ndarray,
):
    return {
        name: compare_against_benchmark(
            target_qs,
            preds_m,
            preds_b,
            actuals,
            window_start=lo,
            window_end=hi,
            exclude_window=exc,
        )
        for name, (lo, hi, exc) in WINDOWS.items()
    }


def run_one_country(
    country: str,
    *,
    public_dir: Path,
    bra_chl_dir: Path,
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
    target_qs = [
        tuple(panel.quarters[t + h] for h in range(1, horizon + 1)) for t in origin_indices
    ]
    actuals = np.stack([panel.values[t + 1 : t + 1 + horizon] for t in origin_indices], axis=0)

    bvar_cfg = MinnesotaBVARConfig()
    preds_ar1 = np.empty((n_orig, horizon, k), dtype=np.float64)
    preds_ar4 = np.empty((n_orig, horizon, k), dtype=np.float64)
    preds_bvar4 = np.empty((n_orig, horizon, k), dtype=np.float64)
    for i, t in enumerate(origin_indices):
        y_tr = panel.values[: t + 1]
        preds_ar1[i] = ar_forecast(fit_ar(y_tr, lags=1), y_tr, horizon=horizon)
        preds_ar4[i] = ar_forecast(fit_ar(y_tr, lags=4), y_tr, horizon=horizon)
        preds_bvar4[i] = bvar_forecast(
            fit_minnesota_bvar(y_tr, bvar_cfg), y_tr, horizon=horizon
        )

    tcfg = TrainConfig(steps=steps, lr=3.0e-2, n_starts=n_starts, seed=20261208)
    uni_static_cfg = PoleMovingConfig(
        n_vars=k,
        hidden_dim=6,
        neural_active=False,
        escape_active=False,
        cross_active=False,
    )
    uni_moving_cfg = PoleMovingConfig(
        n_vars=k,
        hidden_dim=6,
        neural_active=True,
        escape_active=True,
        cross_active=False,
    )

    print(f"[{country}] Fitting pole_ar_uni_static across {n_orig} rolling origins...")
    preds_uni_static, _ = rolling_fit_and_forecast_pole_moving(
        panel.values, origin_indices, uni_static_cfg, tcfg, horizon=horizon
    )
    print(f"[{country}] Fitting pole_moving_ar_uni across {n_orig} rolling origins...")
    preds_uni_moving, lam1_uni = rolling_fit_and_forecast_pole_moving(
        panel.values, origin_indices, uni_moving_cfg, tcfg, horizon=horizon
    )

    elapsed = time.perf_counter() - t0
    out = {
        "country": country,
        "n_origins": n_orig,
        "elapsed_seconds": elapsed,
        "max_abs_lam1_rolling": float(np.max(np.abs(lam1_uni))),
        "frac_lam1_gt_1_rolling": float(np.mean(np.abs(lam1_uni) > 1.0)),
        "scores": {
            "bvar4_rolling": _score_windows(target_qs, preds_bvar4, actuals),
            "ar1_rolling": _score_windows(target_qs, preds_ar1, actuals),
            "ar4_rolling": _score_windows(target_qs, preds_ar4, actuals),
            "pole_ar_uni_static": _score_windows(target_qs, preds_uni_static, actuals),
            "pole_moving_ar_uni": _score_windows(target_qs, preds_uni_moving, actuals),
        },
        "comparisons": {
            "pole_ar_uni_static_vs_bvar4": _compare_windows(
                target_qs, preds_uni_static, preds_bvar4, actuals
            ),
            "pole_moving_ar_uni_vs_bvar4": _compare_windows(
                target_qs, preds_uni_moving, preds_bvar4, actuals
            ),
            "pole_ar_uni_static_vs_ar1": _compare_windows(
                target_qs, preds_uni_static, preds_ar1, actuals
            ),
            "pole_moving_ar_uni_vs_ar1": _compare_windows(
                target_qs, preds_uni_moving, preds_ar1, actuals
            ),
            "pole_moving_ar_uni_vs_uni_static_nested": _compare_windows(
                target_qs, preds_uni_moving, preds_uni_static, actuals
            ),
        },
    }

    for w in (
        "crisis_recovery",
        "calm_expansion",
        "checking_excl_covid",
        "checking_all",
        "full_excl_covid",
    ):
        r_st = out["comparisons"]["pole_ar_uni_static_vs_bvar4"][w]["mean_core_rmse_ratio"]
        r_mv = out["comparisons"]["pole_moving_ar_uni_vs_bvar4"][w]["mean_core_rmse_ratio"]
        r_nest = out["comparisons"]["pole_moving_ar_uni_vs_uni_static_nested"][w][
            "mean_core_rmse_ratio"
        ]
        print(
            f"  [{country}] {w:20s}: uni_static/BVAR4={r_st:.4f}x | "
            f"uni_moving/BVAR4={r_mv:.4f}x | nested(moving/static)={(r_nest - 1.0) * 100:+.2f}%"
        )
    return out


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--public-dir", required=True)
    parser.add_argument("--bra-chl-dir", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--steps", type=int, default=320)
    parser.add_argument("--n-starts", type=int, default=3)
    args = parser.parse_args()

    results: dict[str, Any] = {}
    for c in ("US", "CHL", "BRA"):
        results[c] = run_one_country(
            c,
            public_dir=Path(args.public_dir),
            bra_chl_dir=Path(args.bra_chl_dir),
            steps=args.steps,
            n_starts=args.n_starts,
        )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2, sort_keys=True), encoding="utf-8")
    print(f"Wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
