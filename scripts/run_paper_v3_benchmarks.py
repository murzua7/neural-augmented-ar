"""Run upgraded Lean-verified v3 architectures across 1,000 diverse series & 42 daily series.

Evaluates the four final Lean-verified contractive models on the exact same splits:
  1. hurwitz_euclid_static  (Theorem 18: Q=I Euclidean Hurwitz, dt == 1.0)
  2. clock_warped_euclid    (Theorem 18: Q=I Euclidean Hurwitz + neural clock dt_t)
  3. pole_cascade_static    (Theorems 19-20: Factored 4-pole normal-form cascade, static)
  4. pole_cascade_ar        (Theorems 19-20: Factored 4-pole cascade + neural poles & tank)

Also scores strictly out-of-sample probabilistic uncertainty calibration (Theorem 5:
Gaussian NLL, 90% Winkler interval score, empirical 90% coverage, and tail-shock NLL)
comparing subordinated clock variance `dt_t * s_cal^2` against constant-variance twins.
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

from naar.pole_cascade_ar import (
    PoleCascadeConfig,
    fit_batch_pole_cascade,
    forecast_pole_cascade_origins,
    pole_cascade_forecast,
    pole_cascade_forward,
)
from naar.training import TrainConfig
from naar.univariate_fast import (
    ClockWarpedAR2DConfig,
    clock_ar2d_forecast,
    clock_ar2d_forward,
    decide_causal_differencing,
    evaluate_classical_baselines_1d,
    fit_batch_clock_ar2d,
    forecast_clock_ar2d_origins,
    series_descriptive_stats,
)

jax.config.update("jax_enable_x64", True)

Z_90 = 1.6448536269514722  # Standard normal 95th percentile (two-sided 90% interval)


def _score_point(
    preds: np.ndarray,
    actuals: np.ndarray,
    *,
    mase_denom: float,
    ref_rmse: float,
    horizon_indices: tuple[int, ...],
) -> dict[str, Any]:
    if not np.all(np.isfinite(preds)):
        raise RuntimeError("Verified v3 model emitted non-finite forecast!")
    err = preds - actuals
    rmse = float(np.sqrt(np.mean(err * err)))
    mae = float(np.mean(np.abs(err)))
    mase = float(mae / max(mase_denom, 1e-12))
    by_h = {
        f"h{h}": float(np.sqrt(np.mean(err[:, h - 1] ** 2))) for h in horizon_indices
    }
    return {
        "finite": True,
        "is_blowup": bool(rmse > 5.0 * max(ref_rmse, 1e-8)),
        "rmse": rmse,
        "mae": mae,
        "mase": mase,
        "rmse_by_h": by_h,
    }


def _score_probabilistic_1step(
    y_work: np.ndarray,
    preds_1step: np.ndarray,
    dts_1step: np.ndarray,
    work_train_end: int,
) -> dict[str, float]:
    """Score strictly OOS 1-step Gaussian NLL & 90% Winkler interval using train-only MLE scale.

    `preds_1step[t]` predicts `y_work[t + 1]` causally using `y_work[:t + 1]`, with clock
    `dts_1step[t]`. Training pairs are `t in [1, work_train_end - 2]`; OOS pairs are
    `t >= work_train_end - 1` (target indices `>= work_train_end`, strictly unseen!).
    """
    err = y_work[1:] - preds_1step  # length T - 1, entry t is target t + 1
    tr_end_pair = work_train_end - 1
    tr_err = err[1:tr_end_pair]
    tr_dt = np.maximum(dts_1step[1:tr_end_pair], 1e-6)
    s2_cal = max(float(np.mean((tr_err * tr_err) / tr_dt)), 1e-12)

    oos_err = err[tr_end_pair:]
    oos_dt = np.maximum(dts_1step[tr_end_pair:], 1e-6)
    var_oos = np.maximum(s2_cal * oos_dt, 1e-12)
    sd_oos = np.sqrt(var_oos)

    nll = 0.5 * (np.log(2.0 * np.pi * var_oos) + (oos_err * oos_err) / var_oos)
    abs_e = np.abs(oos_err)
    half_w = Z_90 * sd_oos
    # Strictly proper 90% Winkler interval score (alpha = 0.10)
    winkler = 2.0 * half_w + (2.0 / 0.10) * np.maximum(abs_e - half_w, 0.0)
    cov90 = np.mean(abs_e <= half_w)

    # Tail-crisis NLL on top 10% largest OOS absolute shocks (if >= 20 OOS points)
    if oos_err.size >= 20:
        thr = float(np.percentile(abs_e, 90))
        tail_mask = abs_e >= thr
        tail_nll = float(np.mean(nll[tail_mask]))
        tail_winkler = float(np.mean(winkler[tail_mask]))
    else:
        tail_nll = float(np.mean(nll))
        tail_winkler = float(np.mean(winkler))

    return {
        "n_oos_1step": float(oos_err.size),
        "oos_nll": float(np.mean(nll)),
        "oos_winkler90": float(np.mean(winkler)),
        "oos_cov90": float(cov90),
        "oos_tail10_nll": tail_nll,
        "oos_tail10_winkler90": tail_winkler,
    }


def _v3_configs(r1_max: float) -> dict[str, Any]:
    return {
        "hurwitz_euclid_static": ClockWarpedAR2DConfig(
            hidden_dim=8, clock_active=False, euclidean_dissipative=True
        ),
        "clock_warped_euclid": ClockWarpedAR2DConfig(
            hidden_dim=8, clock_active=True, euclidean_dissipative=True
        ),
        "pole_cascade_static": PoleCascadeConfig(
            hidden_dim=8,
            neural_active=False,
            escape_active=False,
            r1_max=r1_max,
            r2_max=0.88,
            rc_max=0.92,
        ),
        "pole_cascade_ar": PoleCascadeConfig(
            hidden_dim=8,
            neural_active=True,
            escape_active=True,
            r1_max=r1_max,
            r2_max=0.88,
            rc_max=0.92,
        ),
    }


def _run_batch_v3(
    items: list[dict[str, Any]],
    *,
    horizon: int,
    multistep_horizons: tuple[int, ...],
    horizon_report: tuple[int, ...],
    max_train_len: int,
    rollout_stride: int,
    tcfg: TrainConfig,
    r1_max: float,
    save_oos_paths: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    cfgs = _v3_configs(r1_max)
    work_trains = [it["work_train"] for it in items]

    t0 = time.perf_counter()
    hs_p, hs_mu, hs_sd, hs_l = fit_batch_clock_ar2d(
        work_trains,
        cfgs["hurwitz_euclid_static"],
        tcfg,
        max_train_len=max_train_len,
        multistep_horizons=multistep_horizons,
        rollout_stride=rollout_stride,
    )
    cw_p, cw_mu, cw_sd, cw_l = fit_batch_clock_ar2d(
        work_trains,
        cfgs["clock_warped_euclid"],
        tcfg,
        max_train_len=max_train_len,
        multistep_horizons=multistep_horizons,
        rollout_stride=rollout_stride,
    )
    cs_p, cs_mu, cs_sd, cs_l = fit_batch_pole_cascade(
        work_trains,
        cfgs["pole_cascade_static"],
        tcfg,
        max_train_len=max_train_len,
        multistep_horizons=multistep_horizons,
        rollout_stride=rollout_stride,
    )
    cm_p, cm_mu, cm_sd, cm_l = fit_batch_pole_cascade(
        work_trains,
        cfgs["pole_cascade_ar"],
        tcfg,
        max_train_len=max_train_len,
        multistep_horizons=multistep_horizons,
        rollout_stride=rollout_stride,
    )
    print(
        f"    v3 batch n={len(items)} max_L={max_train_len} fitted 4 Lean models "
        f"in {time.perf_counter() - t0:.1f}s"
    )

    jit_hs = jax.jit(
        lambda p, zh: clock_ar2d_forecast(p, cfgs["hurwitz_euclid_static"], zh, horizon=horizon)
    )
    jit_cw = jax.jit(
        lambda p, zh: clock_ar2d_forecast(p, cfgs["clock_warped_euclid"], zh, horizon=horizon)
    )
    jit_cs = jax.jit(
        lambda p, zh: pole_cascade_forecast(p, cfgs["pole_cascade_static"], zh, horizon=horizon)
    )
    jit_cm = jax.jit(
        lambda p, zh: pole_cascade_forecast(p, cfgs["pole_cascade_ar"], zh, horizon=horizon)
    )
    jit_hs_fwd = jax.jit(lambda p, zs: clock_ar2d_forward(p, cfgs["hurwitz_euclid_static"], zs))
    jit_cw_fwd = jax.jit(lambda p, zs: clock_ar2d_forward(p, cfgs["clock_warped_euclid"], zs))
    jit_cs_fwd = jax.jit(lambda p, zs: pole_cascade_forward(p, cfgs["pole_cascade_static"], zs))
    jit_cm_fwd = jax.jit(lambda p, zs: pole_cascade_forward(p, cfgs["pole_cascade_ar"], zs))

    batch_win_len = min(
        min(
            (it["origins"][0] if it["was_differenced"] else it["origins"][0] + 1)
            for it in items
        ),
        max_train_len,
    )

    records: list[dict[str, Any]] = []
    oos_paths: dict[str, Any] = {}

    # Fixed length for 1-step probabilistic forward pass to avoid XLA recompiles across 1,000 series
    min_work_len = min(
        (it["y_full"].size - 1 if it["was_differenced"] else it["y_full"].size) for it in items
    )
    prob_len = min(min_work_len, max_train_len + 64) if not save_oos_paths else None

    for i, it in enumerate(items):
        y_full = it["y_full"]
        origins = it["origins"]
        train_end = it["train_end"]
        was_diff = it["was_differenced"]
        actuals = np.stack([y_full[t_o + 1 : t_o + 1 + horizon] for t_o in origins], axis=0)
        stats = it["stats"]

        cls = evaluate_classical_baselines_1d(
            y_full, origins, train_end, horizon=horizon, was_differenced=was_diff
        )
        ref_naive = float(np.sqrt(np.mean((cls["naive_last"] - actuals) ** 2)))
        ref_ar1 = float(np.sqrt(np.mean((cls["ar1"] - actuals) ** 2)))
        ref_rmse = max(ref_naive, ref_ar1, 1e-8)

        p_hs = jax.tree_util.tree_map(lambda a, idx=i: a[idx], hs_p)
        p_cw = jax.tree_util.tree_map(lambda a, idx=i: a[idx], cw_p)
        p_cs = jax.tree_util.tree_map(lambda a, idx=i: a[idx], cs_p)
        p_cm = jax.tree_util.tree_map(lambda a, idx=i: a[idx], cm_p)

        pr_hs, dg_hs = forecast_clock_ar2d_origins(
            p_hs,
            cfgs["hurwitz_euclid_static"],
            float(hs_mu[i]),
            float(hs_sd[i]),
            y_full,
            origins,
            horizon=horizon,
            was_differenced=was_diff,
            max_hist_len=max_train_len,
            fixed_win_len=batch_win_len,
            forecast_jit=jit_hs,
        )
        pr_cw, dg_cw = forecast_clock_ar2d_origins(
            p_cw,
            cfgs["clock_warped_euclid"],
            float(cw_mu[i]),
            float(cw_sd[i]),
            y_full,
            origins,
            horizon=horizon,
            was_differenced=was_diff,
            max_hist_len=max_train_len,
            fixed_win_len=batch_win_len,
            forecast_jit=jit_cw,
        )
        pr_cs, dg_cs = forecast_pole_cascade_origins(
            p_cs,
            cfgs["pole_cascade_static"],
            float(cs_mu[i]),
            float(cs_sd[i]),
            y_full,
            origins,
            horizon=horizon,
            was_differenced=was_diff,
            max_hist_len=max_train_len,
            fixed_win_len=batch_win_len,
            forecast_jit=jit_cs,
            forward_jit=jit_cs_fwd,
        )
        pr_cm, dg_cm = forecast_pole_cascade_origins(
            p_cm,
            cfgs["pole_cascade_ar"],
            float(cm_mu[i]),
            float(cm_sd[i]),
            y_full,
            origins,
            horizon=horizon,
            was_differenced=was_diff,
            max_hist_len=max_train_len,
            fixed_win_len=batch_win_len,
            forecast_jit=jit_cm,
            forward_jit=jit_cm_fwd,
        )

        # Strictly out-of-sample 1-step probabilistic NLL & 90% Winkler interval calibration
        work_full = np.diff(y_full) if was_diff else y_full
        w_tr_end = train_end - 1 if was_diff else train_end
        if prob_len is not None:
            start_off = work_full.size - prob_len
            w_slice = work_full[start_off:]
            w_tr_local = w_tr_end - start_off
        else:
            w_slice = work_full
            w_tr_local = w_tr_end

        z_hs_s = jnp.asarray((w_slice - float(hs_mu[i])) / float(hs_sd[i]), dtype=jnp.float64)
        z_cw_s = jnp.asarray((w_slice - float(cw_mu[i])) / float(cw_sd[i]), dtype=jnp.float64)
        p1_hs_z, dt1_hs, _ = jit_hs_fwd(p_hs, z_hs_s)
        p1_cw_z, dt1_cw, _ = jit_cw_fwd(p_cw, z_cw_s)

        p1_hs = np.asarray(p1_hs_z, dtype=np.float64) * float(hs_sd[i]) + float(hs_mu[i])
        p1_cw = np.asarray(p1_cw_z, dtype=np.float64) * float(cw_sd[i]) + float(cw_mu[i])
        dt1_hs_np = np.asarray(dt1_hs, dtype=np.float64)
        dt1_cw_np = np.asarray(dt1_cw, dtype=np.float64)

        prob_hs = _score_probabilistic_1step(w_slice, p1_hs, dt1_hs_np, w_tr_local)
        prob_cw = _score_probabilistic_1step(w_slice, p1_cw, dt1_cw_np, w_tr_local)

        # Out-of-sample clock-shock correlation
        oos_dy = np.abs(np.diff(w_slice[max(w_tr_local - 1, 0) :]))
        oos_dt = dt1_cw_np[max(w_tr_local - 1, 0) :]
        nm = min(oos_dy.size, oos_dt.size)
        if nm >= 8 and np.std(oos_dy[:nm]) > 1e-12 and np.std(oos_dt[:nm]) > 1e-12:
            dg_cw["oos_shock_dt_corr"] = float(np.corrcoef(oos_dy[:nm], oos_dt[:nm])[0, 1])
        else:
            dg_cw["oos_shock_dt_corr"] = 0.0

        sid = it["meta"]["series_id"]
        if save_oos_paths:
            z_cm_s = jnp.asarray((w_slice - float(cm_mu[i])) / float(cm_sd[i]), dtype=jnp.float64)
            fwd_cm = jit_cm_fwd(p_cm, z_cm_s)
            lam1_full = np.asarray(fwd_cm["lam1"], dtype=np.float64)
            tank_full = np.asarray(fwd_cm["tank"], dtype=np.float64)
            spend_full = np.asarray(fwd_cm["spend"], dtype=np.float64)
            oos_l1 = lam1_full[max(w_tr_local - 1, 0) :]
            dg_cm["oos_max_abs_lam1"] = float(np.max(np.abs(oos_l1)))
            dg_cm["oos_frac_lam1_gt_1"] = float(np.mean(np.abs(oos_l1) > 1.0))
            dg_cm["oos_min_tank"] = float(np.min(tank_full[max(w_tr_local - 1, 0) :]))
            dg_cm["oos_mean_spend"] = float(np.mean(spend_full[max(w_tr_local - 1, 0) :]))

            if sid in (
                "vol_log_VIXCLS",
                "vol_log_OVXCLS",
                "stress_STLFSI4",
                "stress_T10Y2Y",
                "bubble_CBBTCUSD",
                "bubble_CBETHUSD",
                "bubble_NASDAQCOM",
                "bubble_DCOILWTICO",
            ):
                ctx = max(1, w_tr_local - 250)
                oos_paths[sid] = {
                    "meta": it["meta"],
                    "train_end_offset": int(w_tr_local - ctx),
                    "y": w_slice[ctx:].tolist(),
                    "pred_cw": p1_cw[ctx - 1 :].tolist(),
                    "dt": dt1_cw_np[ctx - 1 :].tolist(),
                    "lam1": lam1_full[ctx - 1 :].tolist(),
                    "tank": tank_full[ctx - 1 :].tolist(),
                }

        scores = {
            "naive_last": _score_point(
                cls["naive_last"],
                actuals,
                mase_denom=stats["mase_denom"],
                ref_rmse=ref_rmse,
                horizon_indices=horizon_report,
            ),
            "ar1": _score_point(
                cls["ar1"],
                actuals,
                mase_denom=stats["mase_denom"],
                ref_rmse=ref_rmse,
                horizon_indices=horizon_report,
            ),
            "ar4": _score_point(
                cls["ar4"],
                actuals,
                mase_denom=stats["mase_denom"],
                ref_rmse=ref_rmse,
                horizon_indices=horizon_report,
            ),
            "hurwitz_euclid_static": _score_point(
                pr_hs,
                actuals,
                mase_denom=stats["mase_denom"],
                ref_rmse=ref_rmse,
                horizon_indices=horizon_report,
            ),
            "clock_warped_euclid": _score_point(
                pr_cw,
                actuals,
                mase_denom=stats["mase_denom"],
                ref_rmse=ref_rmse,
                horizon_indices=horizon_report,
            ),
            "pole_cascade_static": _score_point(
                pr_cs,
                actuals,
                mase_denom=stats["mase_denom"],
                ref_rmse=ref_rmse,
                horizon_indices=horizon_report,
            ),
            "pole_cascade_ar": _score_point(
                pr_cm,
                actuals,
                mase_denom=stats["mase_denom"],
                ref_rmse=ref_rmse,
                horizon_indices=horizon_report,
            ),
        }

        records.append(
            {
                "meta": it["meta"],
                "train_end": int(train_end),
                "was_differenced": bool(was_diff),
                "stats": stats,
                "train_losses": {
                    "hurwitz_euclid_static": float(hs_l[i]),
                    "clock_warped_euclid": float(cw_l[i]),
                    "pole_cascade_static": float(cs_l[i]),
                    "pole_cascade_ar": float(cm_l[i]),
                },
                "scores": scores,
                "probabilistic_1step": {
                    "hurwitz_euclid_static": prob_hs,
                    "clock_warped_euclid": prob_cw,
                },
                "diagnostics": {
                    "hurwitz_euclid_static": dg_hs,
                    "clock_warped_euclid": dg_cw,
                    "pole_cascade_static": dg_cs,
                    "pole_cascade_ar": dg_cm,
                },
            }
        )
    return records, oos_paths


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite", required=True, choices=("diverse", "daily"))
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--shard-idx", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--steps", type=int, default=260)
    parser.add_argument("--n-starts", type=int, default=3)
    args = parser.parse_args()

    t0 = time.perf_counter()
    data_dir = Path(args.data_dir)
    out_path = Path(args.out)

    if args.suite == "diverse":
        meta = json.loads((data_dir / "diverse_1000_meta.json").read_text(encoding="utf-8"))
        npz = np.load(data_dir / "diverse_1000_suite.npz")
        my_series = [
            s for idx, s in enumerate(meta["series"]) if idx % args.num_shards == args.shard_idx
        ]
        horizon = 8
        tail_needed = 12
        buckets: dict[int, list[dict[str, Any]]] = {128: [], 256: [], 512: []}
        for m in my_series:
            y_full = np.asarray(npz[m["series_id"]], dtype=np.float64)
            train_end = y_full.size - tail_needed
            origins = [train_end - 1 + k for k in range(5)]
            y_train = y_full[:train_end]
            was_diff = decide_causal_differencing(y_train)
            work_train = np.diff(y_train) if was_diff else y_train
            it = {
                "meta": m,
                "y_full": y_full,
                "train_end": train_end,
                "origins": origins,
                "was_differenced": was_diff,
                "work_train": work_train,
                "stats": series_descriptive_stats(y_train),
            }
            L = work_train.size
            if L <= 128:
                buckets[128].append(it)
            elif L <= 256:
                buckets[256].append(it)
            else:
                buckets[512].append(it)

        tcfg = TrainConfig(steps=args.steps, lr=3.0e-2, n_starts=args.n_starts, seed=20261209)
        recs: list[dict[str, Any]] = []
        for b_len in (128, 256, 512):
            b_items = buckets[b_len]
            if not b_items:
                continue
            stride = 2 if b_len <= 128 else 4
            for start in range(0, len(b_items), 128):
                chunk = b_items[start : start + 128]
                r_chunk, _ = _run_batch_v3(
                    chunk,
                    horizon=horizon,
                    multistep_horizons=(1, 2, 4, 8),
                    horizon_report=(1, 4, 8),
                    max_train_len=b_len,
                    rollout_stride=stride,
                    tcfg=tcfg,
                    r1_max=0.985,
                    save_oos_paths=False,
                )
                recs.extend(r_chunk)

        out = {
            "suite": "diverse_1000_v3",
            "shard_idx": args.shard_idx,
            "num_shards": args.num_shards,
            "n_series": len(recs),
            "elapsed_seconds": time.perf_counter() - t0,
            "records": recs,
        }
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
        print(
            f"[v3 diverse shard {args.shard_idx}] {len(recs)} series in "
            f"{out['elapsed_seconds']:.1f}s -> {out_path}"
        )
    else:
        meta = json.loads((data_dir / "daily_financial_meta.json").read_text(encoding="utf-8"))
        npz = np.load(data_dir / "daily_financial_suite.npz")
        horizon = 10
        items = []
        for m in meta["series"]:
            y_full = np.asarray(npz[m["series_id"]], dtype=np.float64)
            train_end = int(0.70 * y_full.size)
            origins = sorted(
                {int(round(x)) for x in np.linspace(train_end - 1, y_full.size - horizon - 1, 30)}
            )
            y_train = y_full[:train_end]
            items.append(
                {
                    "meta": m,
                    "y_full": y_full,
                    "train_end": train_end,
                    "origins": origins,
                    "was_differenced": False,
                    "work_train": y_train,
                    "stats": series_descriptive_stats(y_train),
                }
            )
        tcfg = TrainConfig(steps=args.steps, lr=2.5e-2, n_starts=args.n_starts, seed=20261209)
        recs, oos_paths = _run_batch_v3(
            items,
            horizon=horizon,
            multistep_horizons=(1, 2, 5, 10),
            horizon_report=(1, 5, 10),
            max_train_len=1024,
            rollout_stride=8,
            tcfg=tcfg,
            r1_max=0.995,
            save_oos_paths=True,
        )
        out = {
            "suite": "daily_financial_v3",
            "n_series": len(recs),
            "elapsed_seconds": time.perf_counter() - t0,
            "records": recs,
        }
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
        paths_out = out_path.with_name(out_path.stem + "_paths.json")
        paths_out.write_text(json.dumps(oos_paths), encoding="utf-8")
        print(f"[v3 daily] {len(recs)} series in {out['elapsed_seconds']:.1f}s -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
