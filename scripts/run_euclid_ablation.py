"""Verify Lean-proved Euclidean-dissipative Hurwitz fix (`Q = I`) eliminates all 16-17 blow-ups.

Runs `hurwitz_static_euclid` and `clock_warped_euclid` (`euclidean_dissipative=True`) on the
exact same splits of the 5 datasets containing 100% of non-solar Hurwitz blow-ups plus nn5_daily:
`m3_quarterly`, `m3_monthly`, `tourism_monthly`, `traffic_hourly`, and `nn5_daily` (473 series).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import jax
import numpy as np

from naar.training import TrainConfig
from naar.univariate_fast import (
    ClockWarpedAR2DConfig,
    clock_ar2d_forecast,
    decide_causal_differencing,
    evaluate_classical_baselines_1d,
    fit_batch_clock_ar2d,
    forecast_clock_ar2d_origins,
    series_descriptive_stats,
)

jax.config.update("jax_enable_x64", True)

TARGET_DATASETS = (
    "m3_quarterly",
    "m3_monthly",
    "tourism_monthly",
    "traffic_hourly",
    "nn5_daily",
)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--steps", type=int, default=260)
    parser.add_argument("--n-starts", type=int, default=3)
    args = parser.parse_args()

    t0 = time.perf_counter()
    data_dir = Path(args.data_dir)
    meta = json.loads((data_dir / "diverse_1000_meta.json").read_text(encoding="utf-8"))
    npz = np.load(data_dir / "diverse_1000_suite.npz")

    horizon = 8
    n_origins = 5
    tail_needed = horizon + n_origins - 1

    buckets: dict[int, list[dict[str, Any]]] = {128: [], 256: [], 512: []}
    for m in meta["series"]:
        if m["dataset"] not in TARGET_DATASETS:
            continue
        y_full = np.asarray(npz[m["series_id"]], dtype=np.float64)
        train_end = y_full.size - tail_needed
        origins = [train_end - 1 + k for k in range(n_origins)]
        y_train = y_full[:train_end]
        was_diff = decide_causal_differencing(y_train)
        work_train = np.diff(y_train) if was_diff else y_train
        item = {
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
            buckets[128].append(item)
        elif L <= 256:
            buckets[256].append(item)
        else:
            buckets[512].append(item)

    cfg_st = ClockWarpedAR2DConfig(hidden_dim=8, clock_active=False, euclidean_dissipative=True)
    cfg_on = ClockWarpedAR2DConfig(hidden_dim=8, clock_active=True, euclidean_dissipative=True)
    tcfg = TrainConfig(steps=args.steps, lr=3.0e-2, n_starts=args.n_starts, seed=20261209)

    jit_st = jax.jit(lambda p, zh: clock_ar2d_forecast(p, cfg_st, zh, horizon=horizon))
    jit_on = jax.jit(lambda p, zh: clock_ar2d_forecast(p, cfg_on, zh, horizon=horizon))

    records: list[dict[str, Any]] = []
    for b_len in (128, 256, 512):
        b_items = buckets[b_len]
        if not b_items:
            continue
        stride = 2 if b_len <= 128 else 4
        for start in range(0, len(b_items), 128):
            chunk = b_items[start : start + 128]
            work_trains = [it["work_train"] for it in chunk]
            p_st, mu_st, sd_st, _ = fit_batch_clock_ar2d(
                work_trains, cfg_st, tcfg, max_train_len=b_len, rollout_stride=stride
            )
            p_on, mu_on, sd_on, _ = fit_batch_clock_ar2d(
                work_trains, cfg_on, tcfg, max_train_len=b_len, rollout_stride=stride
            )
            win_len = min(
                min(
                    (it["origins"][0] if it["was_differenced"] else it["origins"][0] + 1)
                    for it in chunk
                ),
                b_len,
            )
            for i, it in enumerate(chunk):
                y_full = it["y_full"]
                origins = it["origins"]
                was_diff = it["was_differenced"]
                actuals = np.stack([y_full[t_o + 1 : t_o + 1 + horizon] for t_o in origins], axis=0)
                cls = evaluate_classical_baselines_1d(
                    y_full, origins, it["train_end"], horizon=horizon, was_differenced=was_diff
                )
                ref_ar1 = float(np.sqrt(np.mean((cls["ar1"] - actuals) ** 2)))
                ref_naive = float(np.sqrt(np.mean((cls["naive_last"] - actuals) ** 2)))
                ref_rmse = max(ref_ar1, ref_naive, 1e-8)

                pst_i = jax.tree_util.tree_map(lambda a, idx=i: a[idx], p_st)
                pon_i = jax.tree_util.tree_map(lambda a, idx=i: a[idx], p_on)
                pr_st, _ = forecast_clock_ar2d_origins(
                    pst_i,
                    cfg_st,
                    float(mu_st[i]),
                    float(sd_st[i]),
                    y_full,
                    origins,
                    horizon=horizon,
                    was_differenced=was_diff,
                    max_hist_len=b_len,
                    fixed_win_len=win_len,
                    forecast_jit=jit_st,
                )
                pr_on, _ = forecast_clock_ar2d_origins(
                    pon_i,
                    cfg_on,
                    float(mu_on[i]),
                    float(sd_on[i]),
                    y_full,
                    origins,
                    horizon=horizon,
                    was_differenced=was_diff,
                    max_hist_len=b_len,
                    fixed_win_len=win_len,
                    forecast_jit=jit_on,
                )
                rmse_st = float(np.sqrt(np.mean((pr_st - actuals) ** 2)))
                rmse_on = float(np.sqrt(np.mean((pr_on - actuals) ** 2)))
                records.append(
                    {
                        "series_id": it["meta"]["series_id"],
                        "dataset": it["meta"]["dataset"],
                        "ar1_rmse": ref_ar1,
                        "hurwitz_euclid_rmse": rmse_st,
                        "clock_euclid_rmse": rmse_on,
                        "hurwitz_euclid_blowup": bool(rmse_st > 5.0 * ref_rmse),
                        "clock_euclid_blowup": bool(rmse_on > 5.0 * ref_rmse),
                    }
                )

    elapsed = time.perf_counter() - t0
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps({"n_series": len(records), "elapsed_seconds": elapsed, "records": records}),
        encoding="utf-8",
    )
    b_st = sum(1 for r in records if r["hurwitz_euclid_blowup"])
    b_on = sum(1 for r in records if r["clock_euclid_blowup"])
    print(
        f"Euclidean ablation DONE: N={len(records)} in {elapsed:.1f}s "
        f"| blowups st={b_st} cw={b_on}"
    )
    for ds in TARGET_DATASETS:
        sub = [r for r in records if r["dataset"] == ds]
        r_st = np.median([r["hurwitz_euclid_rmse"] / r["ar1_rmse"] - 1.0 for r in sub]) * 100.0
        r_cw = np.median([r["clock_euclid_rmse"] / r["ar1_rmse"] - 1.0 for r in sub]) * 100.0
        nest = np.median(
            [r["clock_euclid_rmse"] / r["hurwitz_euclid_rmse"] - 1.0 for r in sub]
        ) * 100.0
        bs = sum(1 for r in sub if r["hurwitz_euclid_blowup"])
        bc = sum(1 for r in sub if r["clock_euclid_blowup"])
        print(
            f"  {ds:18s} n={len(sub):3d} | st/AR1={r_st:+6.2f}% cw/AR1={r_cw:+6.2f}% "
            f"| CW/st={nest:+6.2f}% | blowups={bs}/{bc}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
