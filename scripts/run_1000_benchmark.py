"""Batched H200 GPU benchmark for 1,000 diverse real-world series & long daily financial series.

Evaluates 8 matched models on identical chronological train/test splits with zero leakage:
  1. naive_last
  2. ar1
  3. ar4
  4. hurwitz_static (Idea 1 exact static nested control)
  5. clock_warped_ar (Idea 1: 2x2 Hurwitz continuous-time generator + neural clock)
  6. pole_static (Idea 2 exact static nested control, Lean-verified l1 contraction)
  7. pole_moving_ar (Idea 2: moving poles + budgeted bubble escape + Lean-verified l1 cap)
  8. pole_moving_frozen_schur (v1 ablation: frozen-time Schur |lam_i|<0.94, NO l1 cap)
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from naar.pole_moving_ar import PoleMovingConfig, pole_moving_forecast, pole_moving_forward
from naar.training import TrainConfig
from naar.univariate_fast import (
    ClockWarpedAR2DConfig,
    clock_ar2d_forecast,
    clock_ar2d_forward,
    decide_causal_differencing,
    evaluate_classical_baselines_1d,
    fit_batch_clock_ar2d,
    fit_batch_pole_moving_1d,
    forecast_clock_ar2d_origins,
    forecast_pole_1d_origins,
    series_descriptive_stats,
)

jax.config.update("jax_enable_x64", True)

VERIFIED_MODELS = ("hurwitz_static", "clock_warped_ar", "pole_static", "pole_moving_ar")
ALL_MODELS = (
    "naive_last",
    "ar1",
    "ar4",
    "hurwitz_static",
    "clock_warped_ar",
    "pole_static",
    "pole_moving_ar",
    "pole_moving_frozen_schur",
)


def _score_predictions(
    preds: np.ndarray,
    actuals: np.ndarray,
    *,
    mase_denom: float,
    ref_rmse: float,
    horizon_indices: tuple[int, ...],
) -> dict[str, Any]:
    finite = bool(np.all(np.isfinite(preds)))
    if not finite:
        return {
            "finite": False,
            "is_blowup": True,
            "rmse": None,
            "mae": None,
            "mase": None,
            "rmse_by_h": {f"h{h}": None for h in horizon_indices},
        }
    err = preds - actuals
    # Guard against float64 square overflow in uncontracted blowups
    max_abs = float(np.max(np.abs(err)))
    if max_abs > 1e100:
        return {
            "finite": True,
            "is_blowup": True,
            "rmse": float("inf"),
            "mae": max_abs,
            "mase": float("inf"),
            "rmse_by_h": {f"h{h}": float("inf") for h in horizon_indices},
        }
    rmse = float(np.sqrt(np.mean(err * err)))
    mae = float(np.mean(np.abs(err)))
    mase = float(mae / max(mase_denom, 1e-12))
    by_h = {}
    for h in horizon_indices:
        eh = err[:, h - 1]
        by_h[f"h{h}"] = float(np.sqrt(np.mean(eh * eh)))
    is_blowup = bool((not np.isfinite(rmse)) or (rmse > 5.0 * max(ref_rmse, 1e-8)))
    return {
        "finite": True,
        "is_blowup": is_blowup,
        "rmse": rmse,
        "mae": mae,
        "mase": mase,
        "rmse_by_h": by_h,
    }


def _model_configs(
    *,
    r_stable: float = 0.94,
    row_l1_cap: float = 0.97,
    max_excess: float = 0.14,
) -> dict[str, Any]:
    return {
        "hurwitz_static": ClockWarpedAR2DConfig(hidden_dim=8, clock_active=False),
        "clock_warped_ar": ClockWarpedAR2DConfig(hidden_dim=8, clock_active=True),
        "pole_static": PoleMovingConfig(
            n_vars=1,
            hidden_dim=8,
            neural_active=False,
            escape_active=False,
            cross_active=False,
            r_stable=r_stable,
            row_l1_cap=row_l1_cap,
            max_excess=max_excess,
            contract_rows=True,
            esc_bias_init=-2.2,
        ),
        "pole_moving_ar": PoleMovingConfig(
            n_vars=1,
            hidden_dim=8,
            neural_active=True,
            escape_active=True,
            cross_active=False,
            r_stable=r_stable,
            row_l1_cap=row_l1_cap,
            max_excess=max_excess,
            contract_rows=True,
            esc_bias_init=-2.2,
        ),
        "pole_moving_frozen_schur": PoleMovingConfig(
            n_vars=1,
            hidden_dim=8,
            neural_active=True,
            escape_active=False,
            cross_active=False,
            r_stable=r_stable,
            r_secondary=r_stable,
            r_cycle=r_stable,
            contract_rows=False,
            esc_bias_init=-4.0,
        ),
    }


def _run_bucket_batch(
    items: list[dict[str, Any]],
    *,
    horizon: int,
    multistep_horizons: tuple[int, ...],
    horizon_report: tuple[int, ...],
    max_train_len: int,
    rollout_stride: int,
    tcfg: TrainConfig,
    save_oos_paths: bool = False,
    r_stable: float = 0.94,
    row_l1_cap: float = 0.97,
    max_excess: float = 0.14,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Train all 5 JAX models on a length-matched batch via `jax.vmap` and score all 8 models."""
    cfgs = _model_configs(r_stable=r_stable, row_l1_cap=row_l1_cap, max_excess=max_excess)
    work_trains = [it["work_train"] for it in items]

    t0 = time.perf_counter()
    cw_st_p, cw_st_mu, cw_st_sd, cw_st_l = fit_batch_clock_ar2d(
        work_trains,
        cfgs["hurwitz_static"],
        tcfg,
        max_train_len=max_train_len,
        multistep_horizons=multistep_horizons,
        rollout_stride=rollout_stride,
    )
    cw_on_p, cw_on_mu, cw_on_sd, cw_on_l = fit_batch_clock_ar2d(
        work_trains,
        cfgs["clock_warped_ar"],
        tcfg,
        max_train_len=max_train_len,
        multistep_horizons=multistep_horizons,
        rollout_stride=rollout_stride,
    )
    pm_st_p, pm_st_mu, pm_st_sd, pm_st_l = fit_batch_pole_moving_1d(
        work_trains,
        cfgs["pole_static"],
        tcfg,
        max_train_len=max_train_len,
        multistep_horizons=multistep_horizons,
        rollout_stride=rollout_stride,
    )
    pm_on_p, pm_on_mu, pm_on_sd, pm_on_l = fit_batch_pole_moving_1d(
        work_trains,
        cfgs["pole_moving_ar"],
        tcfg,
        max_train_len=max_train_len,
        multistep_horizons=multistep_horizons,
        rollout_stride=rollout_stride,
    )
    pm_un_p, pm_un_mu, pm_un_sd, pm_un_l = fit_batch_pole_moving_1d(
        work_trains,
        cfgs["pole_moving_frozen_schur"],
        tcfg,
        max_train_len=max_train_len,
        multistep_horizons=multistep_horizons,
        rollout_stride=rollout_stride,
    )
    fit_sec = time.perf_counter() - t0
    print(f"    vmap batch n={len(items)} max_L={max_train_len} fitted 5 models in {fit_sec:.1f}s")

    # Compiled forecast/forward helpers reused across all items in the batch
    jit_cw_st = jax.jit(
        lambda p, zh: clock_ar2d_forecast(p, cfgs["hurwitz_static"], zh, horizon=horizon)
    )
    jit_cw_on = jax.jit(
        lambda p, zh: clock_ar2d_forecast(p, cfgs["clock_warped_ar"], zh, horizon=horizon)
    )
    jit_pm_st = jax.jit(
        lambda p, zh: pole_moving_forecast(p, cfgs["pole_static"], zh, horizon=horizon)
    )
    jit_pm_on = jax.jit(
        lambda p, zh: pole_moving_forecast(p, cfgs["pole_moving_ar"], zh, horizon=horizon)
    )
    jit_pm_un = jax.jit(
        lambda p, zh: pole_moving_forecast(p, cfgs["pole_moving_frozen_schur"], zh, horizon=horizon)
    )
    jit_pm_st_fwd = jax.jit(lambda p, zs: pole_moving_forward(p, cfgs["pole_static"], zs))
    jit_pm_on_fwd = jax.jit(lambda p, zs: pole_moving_forward(p, cfgs["pole_moving_ar"], zs))
    jit_pm_un_fwd = jax.jit(
        lambda p, zs: pole_moving_forward(p, cfgs["pole_moving_frozen_schur"], zs)
    )
    jit_cw_on_fwd = jax.jit(lambda p, zs: clock_ar2d_forward(p, cfgs["clock_warped_ar"], zs))

    records: list[dict[str, Any]] = []
    oos_paths: dict[str, Any] = {}

    # Single fixed history window across the entire batch prevents XLA recompilation!
    batch_win_len = min(
        min(
            (it["origins"][0] if it["was_differenced"] else it["origins"][0] + 1)
            for it in items
        ),
        max_train_len,
    )

    for i, it in enumerate(items):
        y_full = it["y_full"]
        origins = it["origins"]
        train_end = it["train_end"]
        was_diff = it["was_differenced"]
        actuals = np.stack([y_full[t_o + 1 : t_o + 1 + horizon] for t_o in origins], axis=0)
        stats = it["stats"]
        mase_denom = stats["mase_denom"]

        # 1-3: Classical baselines
        cls_preds = evaluate_classical_baselines_1d(
            y_full, origins, train_end, horizon=horizon, was_differenced=was_diff
        )

        # 4-5: Idea 1 static + clock-warped
        p_cw_st_i = jax.tree_util.tree_map(lambda a, idx=i: a[idx], cw_st_p)
        p_cw_on_i = jax.tree_util.tree_map(lambda a, idx=i: a[idx], cw_on_p)
        pred_cw_st, diag_cw_st = forecast_clock_ar2d_origins(
            p_cw_st_i,
            cfgs["hurwitz_static"],
            float(cw_st_mu[i]),
            float(cw_st_sd[i]),
            y_full,
            origins,
            horizon=horizon,
            was_differenced=was_diff,
            max_hist_len=max_train_len,
            fixed_win_len=batch_win_len,
            forecast_jit=jit_cw_st,
        )
        pred_cw_on, diag_cw_on = forecast_clock_ar2d_origins(
            p_cw_on_i,
            cfgs["clock_warped_ar"],
            float(cw_on_mu[i]),
            float(cw_on_sd[i]),
            y_full,
            origins,
            horizon=horizon,
            was_differenced=was_diff,
            max_hist_len=max_train_len,
            fixed_win_len=batch_win_len,
            forecast_jit=jit_cw_on,
        )

        # 6-8: Idea 2 static + pole-moving (v2) + frozen-Schur uncontracted (v1)
        p_pm_st_i = jax.tree_util.tree_map(lambda a, idx=i: a[idx], pm_st_p)
        p_pm_on_i = jax.tree_util.tree_map(lambda a, idx=i: a[idx], pm_on_p)
        p_pm_un_i = jax.tree_util.tree_map(lambda a, idx=i: a[idx], pm_un_p)

        pred_pm_st, diag_pm_st = forecast_pole_1d_origins(
            p_pm_st_i,
            cfgs["pole_static"],
            float(pm_st_mu[i]),
            float(pm_st_sd[i]),
            y_full,
            origins,
            horizon=horizon,
            was_differenced=was_diff,
            max_hist_len=max_train_len,
            fixed_win_len=batch_win_len,
            forecast_jit=jit_pm_st,
            forward_jit=jit_pm_st_fwd,
        )
        pred_pm_on, diag_pm_on = forecast_pole_1d_origins(
            p_pm_on_i,
            cfgs["pole_moving_ar"],
            float(pm_on_mu[i]),
            float(pm_on_sd[i]),
            y_full,
            origins,
            horizon=horizon,
            was_differenced=was_diff,
            max_hist_len=max_train_len,
            fixed_win_len=batch_win_len,
            forecast_jit=jit_pm_on,
            forward_jit=jit_pm_on_fwd,
        )
        pred_pm_un, diag_pm_un = forecast_pole_1d_origins(
            p_pm_un_i,
            cfgs["pole_moving_frozen_schur"],
            float(pm_un_mu[i]),
            float(pm_un_sd[i]),
            y_full,
            origins,
            horizon=horizon,
            was_differenced=was_diff,
            max_hist_len=max_train_len,
            fixed_win_len=batch_win_len,
            forecast_jit=jit_pm_un,
            forward_jit=jit_pm_un_fwd,
        )

        all_preds = {
            "naive_last": cls_preds["naive_last"],
            "ar1": cls_preds["ar1"],
            "ar4": cls_preds["ar4"],
            "hurwitz_static": pred_cw_st,
            "clock_warped_ar": pred_cw_on,
            "pole_static": pred_pm_st,
            "pole_moving_ar": pred_pm_on,
            "pole_moving_frozen_schur": pred_pm_un,
        }

        # Strict finiteness enforcement on all Lean-verified models
        for vm in VERIFIED_MODELS:
            if not np.all(np.isfinite(all_preds[vm])):
                raise RuntimeError(
                    f"Verified model {vm} emitted non-finite forecast on {it['meta']['series_id']}!"
                )

        # Reference RMSE for blow-up threshold (max of naive and AR1)
        ref_naive = float(np.sqrt(np.mean((all_preds["naive_last"] - actuals) ** 2)))
        ref_ar1 = float(np.sqrt(np.mean((all_preds["ar1"] - actuals) ** 2)))
        ref_rmse = max(ref_naive, ref_ar1, 1e-8)

        scores = {
            m: _score_predictions(
                all_preds[m],
                actuals,
                mase_denom=mase_denom,
                ref_rmse=ref_rmse,
                horizon_indices=horizon_report,
            )
            for m in ALL_MODELS
        }

        # Optional detailed out-of-sample causal trajectories for daily financial flagship plots
        sid = it["meta"]["series_id"]
        if save_oos_paths:
            work_full = np.diff(y_full) if was_diff else y_full
            z_cw = jnp.asarray(
                (work_full - float(cw_on_mu[i])) / float(cw_on_sd[i]), dtype=jnp.float64
            )
            _, dts_full, _ = jit_cw_on_fwd(p_cw_on_i, z_cw)
            dts_np = np.asarray(dts_full, dtype=np.float64)
            z_pm = jnp.asarray(
                ((work_full - float(pm_on_mu[i])) / float(pm_on_sd[i]))[:, None],
                dtype=jnp.float64,
            )
            fwd_pm = jit_pm_on_fwd(p_pm_on_i, z_pm)
            lam1_full = np.asarray(fwd_pm["lam1"][:, 0], dtype=np.float64)
            tank_full = np.asarray(fwd_pm["tank"][:, 0], dtype=np.float64)
            spend_full = np.asarray(fwd_pm["spend"][:, 0], dtype=np.float64)

            # Out-of-sample shock-clock correlation (strictly after train_end!)
            oos_dy = np.abs(np.diff(y_full[train_end - 1 :]))
            oos_dt = dts_np[train_end - 1 :]
            n_m = min(oos_dy.size, oos_dt.size)
            if n_m >= 10 and np.std(oos_dy[:n_m]) > 1e-12 and np.std(oos_dt[:n_m]) > 1e-12:
                shock_dt_corr = float(np.corrcoef(oos_dy[:n_m], oos_dt[:n_m])[0, 1])
            else:
                shock_dt_corr = 0.0
            diag_cw_on["oos_shock_dt_corr"] = shock_dt_corr

            # Full OOS pole audit
            oos_lam1 = lam1_full[max(train_end - 4, 0) :]
            oos_tank = tank_full[max(train_end - 4, 0) :]
            oos_spend = spend_full[max(train_end - 4, 0) :]
            diag_pm_on["oos_max_abs_lam1"] = float(np.max(np.abs(oos_lam1)))
            diag_pm_on["oos_frac_lam1_gt_1"] = float(np.mean(np.abs(oos_lam1) > 1.0))
            diag_pm_on["oos_min_tank"] = float(np.min(oos_tank))
            diag_pm_on["oos_mean_spend"] = float(np.mean(oos_spend))

            # Save compact trajectory for flagship plotting series
            if sid in (
                "vol_log_VIXCLS",
                "vol_log_OVXCLS",
                "spread_log_BAMLH0A0HYM2",
                "bubble_CBBTCUSD",
                "bubble_CBETHUSD",
                "bubble_NASDAQCOM",
                "bubble_DCOILWTICO",
                "rvol20_DHHNGSP",
                "stress_STLFSI4",
            ):
                # Store every point of the OOS tail (plus last 250 training points for context)
                ctx_start = max(4, train_end - 250)
                oos_paths[sid] = {
                    "meta": it["meta"],
                    "train_end_offset": int(train_end - ctx_start),
                    "y": y_full[ctx_start:].tolist(),
                    "dt": dts_np[ctx_start - 1 :].tolist(),
                    "lam1": lam1_full[ctx_start - 4 :].tolist(),
                    "tank": tank_full[ctx_start - 4 :].tolist(),
                    "spend": spend_full[ctx_start - 4 :].tolist(),
                }

        records.append(
            {
                "meta": it["meta"],
                "train_end": int(train_end),
                "n_origins": len(origins),
                "horizon": int(horizon),
                "was_differenced": bool(was_diff),
                "stats": stats,
                "train_losses": {
                    "hurwitz_static": float(cw_st_l[i]),
                    "clock_warped_ar": float(cw_on_l[i]),
                    "pole_static": float(pm_st_l[i]),
                    "pole_moving_ar": float(pm_on_l[i]),
                    "pole_moving_frozen_schur": float(pm_un_l[i]),
                },
                "scores": scores,
                "diagnostics": {
                    "hurwitz_static": diag_cw_st,
                    "clock_warped_ar": diag_cw_on,
                    "pole_static": diag_pm_st,
                    "pole_moving_ar": diag_pm_on,
                    "pole_moving_frozen_schur": diag_pm_un,
                },
            }
        )
    return records, oos_paths


def run_diverse_suite(
    data_dir: Path,
    out_path: Path,
    *,
    shard_idx: int,
    num_shards: int,
    steps: int,
    n_starts: int,
    batch_size: int,
) -> None:
    t0 = time.perf_counter()
    meta = json.loads((data_dir / "diverse_1000_meta.json").read_text(encoding="utf-8"))
    npz = np.load(data_dir / "diverse_1000_suite.npz")

    all_series = meta["series"]
    my_series = [s for idx, s in enumerate(all_series) if idx % num_shards == shard_idx]
    print(
        f"[diverse shard {shard_idx}/{num_shards}] {len(my_series)} series "
        f"(total={len(all_series)}), steps={steps}, n_starts={n_starts}"
    )

    horizon = 8
    n_origins = 5
    tail_needed = horizon + n_origins - 1  # 12 strictly OOS points

    # Prepare items and bucket by training length for fast vmap with minimal padding
    buckets: dict[int, list[dict[str, Any]]] = {128: [], 256: [], 512: []}
    for m in my_series:
        y_full = np.asarray(npz[m["series_id"]], dtype=np.float64)
        n_obs = y_full.size
        train_end = n_obs - tail_needed
        origins = [train_end - 1 + k for k in range(n_origins)]
        y_train = y_full[:train_end]
        was_diff = decide_causal_differencing(y_train)
        work_train = np.diff(y_train) if was_diff else y_train
        stats = series_descriptive_stats(y_train)
        item = {
            "meta": m,
            "y_full": y_full,
            "train_end": train_end,
            "origins": origins,
            "was_differenced": was_diff,
            "work_train": work_train,
            "stats": stats,
        }
        L = work_train.size
        if L <= 128:
            buckets[128].append(item)
        elif L <= 256:
            buckets[256].append(item)
        else:
            buckets[512].append(item)

    tcfg = TrainConfig(steps=steps, lr=3.0e-2, n_starts=n_starts, seed=20261209)
    all_records: list[dict[str, Any]] = []
    for b_len in (128, 256, 512):
        b_items = buckets[b_len]
        if not b_items:
            continue
        stride = 2 if b_len <= 128 else 4
        print(f"  Bucket <= {b_len}: {len(b_items)} series (stride={stride})")
        for start in range(0, len(b_items), batch_size):
            chunk = b_items[start : start + batch_size]
            recs, _ = _run_bucket_batch(
                chunk,
                horizon=horizon,
                multistep_horizons=(1, 2, 4, 8),
                horizon_report=(1, 4, 8),
                max_train_len=b_len,
                rollout_stride=stride,
                tcfg=tcfg,
                save_oos_paths=False,
            )
            all_records.extend(recs)

    elapsed = time.perf_counter() - t0
    out = {
        "suite": "diverse_1000",
        "shard_idx": shard_idx,
        "num_shards": num_shards,
        "n_series": len(all_records),
        "elapsed_seconds": elapsed,
        "train_config": {"steps": steps, "lr": tcfg.lr, "n_starts": n_starts, "seed": tcfg.seed},
        "records": all_records,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(
        f"[diverse shard {shard_idx}] Completed {len(all_records)} series "
        f"in {elapsed:.1f}s -> {out_path}"
    )


def run_daily_suite(
    data_dir: Path,
    out_path: Path,
    *,
    steps: int,
    n_starts: int,
    r_stable: float = 0.94,
    row_l1_cap: float = 0.97,
    max_excess: float = 0.14,
) -> None:
    t0 = time.perf_counter()
    meta = json.loads((data_dir / "daily_financial_meta.json").read_text(encoding="utf-8"))
    npz = np.load(data_dir / "daily_financial_suite.npz")

    horizon = 10
    n_origins = 30
    max_train_len = 1024

    items: list[dict[str, Any]] = []
    for m in meta["series"]:
        y_full = np.asarray(npz[m["series_id"]], dtype=np.float64)
        n_obs = y_full.size
        train_end = int(0.70 * n_obs)
        # 30 evenly-spaced strictly out-of-sample origins across final 30%
        lo_o = train_end - 1
        hi_o = n_obs - horizon - 1
        origins = sorted({int(round(x)) for x in np.linspace(lo_o, hi_o, n_origins)})
        y_train = y_full[:train_end]
        stats = series_descriptive_stats(y_train)
        items.append(
            {
                "meta": m,
                "y_full": y_full,
                "train_end": train_end,
                "origins": origins,
                "was_differenced": False,
                "work_train": y_train,
                "stats": stats,
            }
        )

    print(
        f"[daily financial suite] {len(items)} long series, "
        f"max_train_len={max_train_len}, H={horizon}, M={n_origins}, "
        f"r_stable={r_stable}, row_l1_cap={row_l1_cap}"
    )
    tcfg = TrainConfig(steps=steps, lr=2.5e-2, n_starts=n_starts, seed=20261209)
    records, oos_paths = _run_bucket_batch(
        items,
        horizon=horizon,
        multistep_horizons=(1, 2, 5, 10),
        horizon_report=(1, 5, 10),
        max_train_len=max_train_len,
        rollout_stride=8,
        tcfg=tcfg,
        save_oos_paths=True,
        r_stable=r_stable,
        row_l1_cap=row_l1_cap,
        max_excess=max_excess,
    )

    elapsed = time.perf_counter() - t0
    out = {
        "suite": "daily_financial",
        "n_series": len(records),
        "elapsed_seconds": elapsed,
        "train_config": {"steps": steps, "lr": tcfg.lr, "n_starts": n_starts, "seed": tcfg.seed},
        "records": records,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    paths_file = out_path.with_name(out_path.stem + "_paths.json")
    paths_file.write_text(json.dumps(oos_paths), encoding="utf-8")
    print(f"[daily suite] Completed {len(records)} series in {elapsed:.1f}s -> {out_path}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite", required=True, choices=("diverse", "daily"))
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--shard-idx", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--steps", type=int, default=260)
    parser.add_argument("--n-starts", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--r-stable", type=float, default=0.94)
    parser.add_argument("--row-l1-cap", type=float, default=0.97)
    parser.add_argument("--max-excess", type=float, default=0.14)
    args = parser.parse_args()

    if args.suite == "diverse":
        run_diverse_suite(
            Path(args.data_dir),
            Path(args.out),
            shard_idx=args.shard_idx,
            num_shards=args.num_shards,
            steps=args.steps,
            n_starts=args.n_starts,
            batch_size=args.batch_size,
        )
    else:
        run_daily_suite(
            Path(args.data_dir),
            Path(args.out),
            steps=args.steps,
            n_starts=args.n_starts,
            r_stable=args.r_stable,
            row_l1_cap=args.row_l1_cap,
            max_excess=args.max_excess,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
