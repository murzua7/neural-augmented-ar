"""Generate publication-grade PDF/PNG figures, LaTeX tables, and derived-number manifest."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
from scipy.stats import wilcoxon

matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.labelsize": 9.5,
        "legend.fontsize": 8.2,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)


def _boot_ci(arr: np.ndarray, *, stat: str = "median", n_boot: int = 5000, seed: int = 42):
    rng = np.random.default_rng(seed)
    n = arr.size
    if n < 3:
        v = float(np.median(arr) if stat == "median" else np.mean(arr))
        return v, v
    idx = rng.integers(0, n, size=(n_boot, n))
    samp = arr[idx]
    est = np.median(samp, axis=1) if stat == "median" else np.mean(samp, axis=1)
    lo, hi = np.percentile(est, [2.5, 97.5])
    return float(lo), float(hi)


def paired_ratio_stats(
    recs: list[dict[str, Any]],
    ma: str,
    mb: str,
    *,
    hk: str | None = None,
) -> dict[str, Any]:
    lrs = []
    for r in recs:
        sa = r["scores"][ma]
        sb = r["scores"][mb]
        va = sa["rmse"] if hk is None else sa["rmse_by_h"].get(hk)
        vb = sb["rmse"] if hk is None else sb["rmse_by_h"].get(hk)
        if va is None or vb is None or not (np.isfinite(va) and np.isfinite(vb)):
            continue
        if va > 0.0 and vb > 0.0:
            lrs.append(float(np.log(va / vb)))
    arr = np.asarray(lrs, dtype=np.float64)
    n = int(arr.size)
    if n == 0:
        return {"n": 0}
    med = float(np.median(arr))
    lo, hi = _boot_ci(arr, stat="median")
    t_lo, t_hi = np.percentile(arr, [2.5, 97.5])
    trim = float(np.mean(arr[(arr >= t_lo) & (arr <= t_hi)]))
    win = float(np.mean(arr < 0.0)) * 100.0
    p_val = 1.0
    if n >= 5 and float(np.max(np.abs(arr))) > 1e-15:
        _, pv = wilcoxon(arr, zero_method="wilcox", alternative="two-sided")
        p_val = float(pv)
    return {
        "n": n,
        "median_pct": (float(np.exp(med)) - 1.0) * 100.0,
        "ci_lo_pct": (float(np.exp(lo)) - 1.0) * 100.0,
        "ci_hi_pct": (float(np.exp(hi)) - 1.0) * 100.0,
        "trimmed_pct": (float(np.exp(trim)) - 1.0) * 100.0,
        "win_pct": win,
        "p_wilcoxon": p_val,
        "p95_ratio": float(np.exp(np.percentile(arr, 95))),
        "p99_ratio": float(np.exp(np.percentile(arr, 99))),
        "max_ratio": float(np.exp(np.max(arr))),
    }


def paired_diff_stats(vals_a: np.ndarray, vals_b: np.ndarray) -> dict[str, Any]:
    """Paired difference `a - b` (negative favors `a`, e.g., lower NLL or Winkler score)."""
    mask = np.isfinite(vals_a) & np.isfinite(vals_b)
    d = vals_a[mask] - vals_b[mask]
    n = int(d.size)
    if n == 0:
        return {"n": 0}
    med = float(np.median(d))
    mean = float(np.mean(d))
    lo, hi = _boot_ci(d, stat="median")
    win = float(np.mean(d < 0.0)) * 100.0
    p_val = 1.0
    if n >= 5 and float(np.max(np.abs(d))) > 1e-15:
        _, pv = wilcoxon(d, zero_method="wilcox", alternative="two-sided")
        p_val = float(pv)
    return {
        "n": n,
        "median_diff": med,
        "ci_lo": lo,
        "ci_hi": hi,
        "mean_diff": mean,
        "win_pct": win,
        "p_wilcoxon": p_val,
    }


def merge_records_v2_v3(
    v2_recs: list[dict[str, Any]],
    v3_recs: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Join v2 and v3 results by `series_id` into unified 11-model records."""
    by_id = {r["meta"]["series_id"]: r for r in v3_recs}
    merged = []
    for r2 in v2_recs:
        sid = r2["meta"]["series_id"]
        if sid not in by_id:
            continue
        r3 = by_id[sid]
        scores = dict(r2["scores"])
        for mk in (
            "hurwitz_euclid_static",
            "clock_warped_euclid",
            "pole_cascade_static",
            "pole_cascade_ar",
        ):
            scores[mk] = r3["scores"][mk]
        diags = dict(r2["diagnostics"])
        for mk in (
            "hurwitz_euclid_static",
            "clock_warped_euclid",
            "pole_cascade_static",
            "pole_cascade_ar",
        ):
            diags[mk] = r3["diagnostics"][mk]
        merged.append(
            {
                "meta": r2["meta"],
                "was_differenced": r2["was_differenced"],
                "stats": r2["stats"],
                "scores": scores,
                "probabilistic_1step": r3["probabilistic_1step"],
                "diagnostics": diags,
            }
        )
    return merged


def _save_fig(fig: plt.Figure, base_path: Path) -> None:
    fig.savefig(base_path.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(base_path.with_suffix(".png"), dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_fig1_stability_gap(
    macro_v1: dict[str, Any],
    macro_v2: dict[str, Any],
    active_1000: list[dict[str, Any]],
    fig_dir: Path,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.1))

    # Left: Macro US post-COVID blow-up (v1 frozen-Schur vs v2 Lean JSR)
    ax = axes[0]
    us1 = macro_v1["US"]["comparisons"]["vs_bvar4_rolling"]
    us2 = macro_v2["US"]["comparisons"]["vs_bvar4_rolling"]
    labels = [
        "AR(1)\nRolling",
        "Pole-Moving\nUni (v1 Schur)",
        "Pole-Moving\nVAR (v1 Schur)",
        "Pole-Moving\nUni (v2 JSR)",
        "Pole-Moving\nVAR (v2 JSR)",
    ]
    vals = [
        us2["ar1_rolling"]["checking_excl_covid"]["mean_core_rmse_ratio"],
        us1["pole_moving_ar_uni"]["checking_excl_covid"]["mean_core_rmse_ratio"],
        us1["pole_moving_var"]["checking_excl_covid"]["mean_core_rmse_ratio"],
        us2["pole_moving_ar_uni"]["checking_excl_covid"]["mean_core_rmse_ratio"],
        us2["pole_moving_var"]["checking_excl_covid"]["mean_core_rmse_ratio"],
    ]
    colors = ["#64748b", "#dc2626", "#991b1b", "#0f766e", "#115e59"]
    x = np.arange(len(labels))
    bars = ax.bar(x, vals, width=0.58, color=colors)
    ax.axhline(1.0, color="#1e293b", linestyle="--", linewidth=1.0, label="Rolling BVAR(4) = 1.0")
    ax.set_yscale("log")
    ax.set_ylim(0.5, 160.0)
    for b, v in zip(bars, vals, strict=True):
        ax.text(
            b.get_x() + b.get_width() / 2,
            v * 1.15,
            f"{v:.2f}x",
            ha="center",
            va="bottom",
            fontsize=8.2,
            fontweight="bold",
        )
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7.8)
    ax.set_ylabel("Mean 4-Target RMSE / BVAR(4) (log scale)")
    ax.set_title("(a) Discrete Failure: US Checking Excl. Lockdowns")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="upper right")

    # Right: Continuous-time non-normal failure across 925 active Monash series
    ax2 = axes[1]
    specs = [
        ("clock_warped_ar", "Clock-Warped (Free Q)", "#dc2626", "-", 2.1),
        ("hurwitz_static", "Hurwitz Static (Free Q)", "#f97316", "--", 1.7),
        ("clock_warped_euclid", "Clock-Warped (Q=I, Thm. 3)", "#2563eb", "-", 2.0),
        ("pole_cascade_ar", "Pole-Cascade (Thm. 6b)", "#0f766e", "-", 2.1),
        ("pole_moving_ar", "Direct Pole l1-JSR (Thm. 6a)", "#6366f1", ":", 1.8),
        ("ar4", "Classical AR(4)", "#64748b", "-.", 1.5),
    ]
    n = len(active_1000)
    q_idx = np.arange(int(0.90 * n), n)
    pcts = 100.0 * (q_idx + 1) / n
    for mk, lbl, col, ls, lw in specs:
        rs = sorted(
            min(r["scores"][mk]["rmse"] / max(r["scores"]["ar1"]["rmse"], 1e-12), 100.0)
            for r in active_1000
        )
        ax2.plot(pcts, np.asarray(rs)[q_idx], color=col, linestyle=ls, linewidth=lw, label=lbl)
    ax2.axhline(1.0, color="#1e293b", linestyle="--", linewidth=0.9)
    ax2.set_yscale("log")
    ax2.set_xlabel(f"Upper-Tail Percentile Across {n} Active Series (%)")
    ax2.set_ylabel("RMSE / AR(1) Ratio (log scale, capped at 100x)")
    ax2.set_title("(b) Continuous Failure & Lean Fixes (90th to 100th Pct)")
    ax2.grid(alpha=0.25)
    ax2.legend(loc="upper left", fontsize=7.4)

    fig.tight_layout()
    _save_fig(fig, fig_dir / "fig1_stability_gap")


def plot_fig2_1000_series_forest(active_1000: list[dict[str, Any]], fig_dir: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.6))

    # Left: Paired nested deltas by dataset for our two final Lean-verified architectures
    by_ds: dict[str, list[dict[str, Any]]] = {}
    for r in active_1000:
        by_ds.setdefault(r["meta"]["dataset"], []).append(r)
    ds_names = sorted(by_ds.keys())
    y = np.arange(len(ds_names))

    cw_m, cw_lo, cw_hi = [], [], []
    pc_m, pc_lo, pc_hi = [], [], []
    for ds in ds_names:
        sc = paired_ratio_stats(by_ds[ds], "clock_warped_euclid", "hurwitz_euclid_static")
        sp = paired_ratio_stats(by_ds[ds], "pole_cascade_ar", "pole_cascade_static")
        cw_m.append(sc["median_pct"])
        cw_lo.append(sc["median_pct"] - sc["ci_lo_pct"])
        cw_hi.append(sc["ci_hi_pct"] - sc["median_pct"])
        pc_m.append(sp["median_pct"])
        pc_lo.append(sp["median_pct"] - sp["ci_lo_pct"])
        pc_hi.append(sp["ci_hi_pct"] - sp["median_pct"])

    ax = axes[0]
    ax.axvline(0.0, color="#1e293b", linestyle="--", linewidth=1.0)
    ax.errorbar(
        cw_m,
        y + 0.16,
        xerr=[cw_lo, cw_hi],
        fmt="o",
        color="#2563eb",
        capsize=3,
        markersize=5,
        label="Clock-Warped (Q=I) vs Static Twin",
    )
    ax.errorbar(
        pc_m,
        y - 0.16,
        xerr=[pc_lo, pc_hi],
        fmt="s",
        color="#0f766e",
        capsize=3,
        markersize=5,
        label="Pole-Cascade vs Static Twin",
    )
    ax.set_yticks(y)
    ax.set_yticklabels([f"{d.replace('_', ' ')} (n={len(by_ds[d])})" for d in ds_names], fontsize=8)
    ax.set_xlabel("Median Paired RMSE Change vs Exact Static Twin (%)")
    ax.set_title("(a) Nested Neural Effect by Dataset (95% Bootstrap CI)")
    ax.grid(axis="x", alpha=0.25)
    ax.legend(loc="upper right", fontsize=7.6, framealpha=0.95)

    # Right: Stratification by series length and forecast horizon
    ax2 = axes[1]
    strata_defs = [
        ("Horizon h=1", active_1000, "h1"),
        ("Horizon h=4", active_1000, "h4"),
        ("Horizon h=8", active_1000, "h8"),
        ("Length < 100", [r for r in active_1000 if r["meta"]["length"] < 100], None),
        (
            "Length 100-300",
            [r for r in active_1000 if 100 <= r["meta"]["length"] <= 300],
            None,
        ),
        (
            "Length 301-800",
            [r for r in active_1000 if 300 < r["meta"]["length"] <= 800],
            None,
        ),
        ("Length > 800", [r for r in active_1000 if r["meta"]["length"] > 800], None),
        ("Stationary (raw)", [r for r in active_1000 if not r["was_differenced"]], None),
        ("Differenced (I(1))", [r for r in active_1000 if r["was_differenced"]], None),
    ]
    y2 = np.arange(len(strata_defs))
    cm2, clo2, chi2 = [], [], []
    pm2, plo2, phi2 = [], [], []
    lbls2 = []
    for nm, sub, hk in strata_defs:
        sc = paired_ratio_stats(sub, "clock_warped_euclid", "hurwitz_euclid_static", hk=hk)
        sp = paired_ratio_stats(sub, "pole_cascade_ar", "pole_cascade_static", hk=hk)
        cm2.append(sc["median_pct"])
        clo2.append(sc["median_pct"] - sc["ci_lo_pct"])
        chi2.append(sc["ci_hi_pct"] - sc["median_pct"])
        pm2.append(sp["median_pct"])
        plo2.append(sp["median_pct"] - sp["ci_lo_pct"])
        phi2.append(sp["ci_hi_pct"] - sp["median_pct"])
        lbls2.append(f"{nm} (n={len(sub)})")

    ax2.axvline(0.0, color="#1e293b", linestyle="--", linewidth=1.0)
    ax2.errorbar(cm2, y2 + 0.16, xerr=[clo2, chi2], fmt="o", color="#2563eb", capsize=3, markersize=5)
    ax2.errorbar(pm2, y2 - 0.16, xerr=[plo2, phi2], fmt="s", color="#0f766e", capsize=3, markersize=5)
    ax2.set_yticks(y2)
    ax2.set_yticklabels(lbls2, fontsize=8)
    ax2.set_xlabel("Median Paired RMSE Change vs Exact Static Twin (%)")
    ax2.set_title("(b) Effect by Horizon, Sample Length, and Stationarity")
    ax2.grid(axis="x", alpha=0.25)

    fig.tight_layout()
    _save_fig(fig, fig_dir / "fig2_1000_series_forest")


def plot_fig3_daily_and_prob(
    daily_merged: list[dict[str, Any]],
    daily_cap94: list[dict[str, Any]],
    active_1000: list[dict[str, Any]],
    fig_dir: Path,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.1))

    # Left: Daily financial 42-series median RMSE % vs AR(1) showing l1-cap -> Pole-Cascade recovery
    ax = axes[0]
    m_specs = [
        ("AR(4)", paired_ratio_stats(daily_merged, "ar4", "ar1"), "#64748b"),
        ("Direct Pole\nl1 (r=0.94)", paired_ratio_stats(daily_cap94, "pole_moving_ar", "ar1"), "#dc2626"),
        ("Direct Pole\nl1 (r=0.995)", paired_ratio_stats(daily_merged, "pole_moving_ar", "ar1"), "#f59e0b"),
        ("Pole-Cascade\nStatic", paired_ratio_stats(daily_merged, "pole_cascade_static", "ar1"), "#0d9488"),
        ("Pole-Cascade\nNeural", paired_ratio_stats(daily_merged, "pole_cascade_ar", "ar1"), "#0f766e"),
        ("Clock-Warped\n(Q=I)", paired_ratio_stats(daily_merged, "clock_warped_euclid", "ar1"), "#2563eb"),
    ]
    x = np.arange(len(m_specs))
    meds = [s["median_pct"] for _, s, _ in m_specs]
    cols = [c for _, _, c in m_specs]
    bars = ax.bar(x, meds, width=0.58, color=cols)
    ax.axhline(0.0, color="#1e293b", linestyle="--", linewidth=1.0)
    for b, v in zip(bars, meds, strict=True):
        va = "bottom" if v >= 0 else "top"
        off = 0.6 if v >= 0 else -0.6
        ax.text(
            b.get_x() + b.get_width() / 2,
            v + off,
            f"{v:+.1f}%",
            ha="center",
            va=va,
            fontsize=8.2,
            fontweight="bold",
        )
    ax.set_xticks(x)
    ax.set_xticklabels([nm for nm, _, _ in m_specs], fontsize=7.6)
    ax.set_ylim(-5.8, 23.2)
    ax.set_ylabel("Median RMSE Change vs AR(1) (%)")
    ax.set_title("(a) 42 Daily Market Series: Removing the l1 Momentum Cost")
    ax.grid(axis="y", alpha=0.25)

    # Right: Strictly OOS probabilistic calibration (Clock-Warped vs Constant-Variance Static Twin)
    ax2 = axes[1]

    def _prob_summary(recs: list[dict[str, Any]]):
        nll_d = np.array(
            [
                r["probabilistic_1step"]["clock_warped_euclid"]["oos_nll"]
                - r["probabilistic_1step"]["hurwitz_euclid_static"]["oos_nll"]
                for r in recs
            ]
        )
        tnll_d = np.array(
            [
                r["probabilistic_1step"]["clock_warped_euclid"]["oos_tail10_nll"]
                - r["probabilistic_1step"]["hurwitz_euclid_static"]["oos_tail10_nll"]
                for r in recs
            ]
        )
        wink_pct = np.array(
            [
                (
                    r["probabilistic_1step"]["clock_warped_euclid"]["oos_winkler90"]
                    / max(r["probabilistic_1step"]["hurwitz_euclid_static"]["oos_winkler90"], 1e-12)
                    - 1.0
                )
                * 100.0
                for r in recs
            ]
        )
        twink_pct = np.array(
            [
                (
                    r["probabilistic_1step"]["clock_warped_euclid"]["oos_tail10_winkler90"]
                    / max(
                        r["probabilistic_1step"]["hurwitz_euclid_static"]["oos_tail10_winkler90"],
                        1e-12,
                    )
                    - 1.0
                )
                * 100.0
                for r in recs
            ]
        )
        return nll_d, tnll_d, wink_pct, twink_pct

    dn, dtn, dw, dtw = _prob_summary(daily_merged)
    mn, mtn, mw, mtw = _prob_summary(active_1000)

    metrics = [
        ("Daily (42)\nOOS NLL", float(np.mean(dn < 0) * 100), float(np.median(dn)), "nats"),
        ("Daily (42)\n90% Winkler", float(np.mean(dw < 0) * 100), float(np.median(dw)), "%"),
        ("Daily (42)\nTop-10% Tail NLL", float(np.mean(dtn < 0) * 100), float(np.median(dtn)), "nats"),
        ("Monash (925)\nOOS NLL", float(np.mean(mn < 0) * 100), float(np.median(mn)), "nats"),
        ("Monash (925)\n90% Winkler", float(np.mean(mw < 0) * 100), float(np.median(mw)), "%"),
    ]
    yp = np.arange(len(metrics))
    wins = [m[1] for m in metrics]
    bar_cols = ["#2563eb" if w >= 50 else "#94a3b8" for w in wins]
    ax2.axvline(50.0, color="#1e293b", linestyle="--", linewidth=1.0)
    ax2.barh(yp, wins, height=0.52, color=bar_cols)
    for i, (_, w, med, unit) in enumerate(metrics):
        txt = f"{w:.1f}% (med {med:+.3f} {unit})" if unit == "nats" else f"{w:.1f}% (med {med:+.2f}%)"
        ax2.text(min(w + 1.2, 99.0), yp[i], txt, va="center", ha="left", fontsize=7.6)
    ax2.set_yticks(yp)
    ax2.set_yticklabels([m[0] for m in metrics], fontsize=8)
    ax2.set_xlim(0, 130)
    ax2.set_xlabel("Win Rate of Subordinated Clock vs Constant-Variance Twin (%)")
    ax2.set_title("(b) Out-of-Sample Probabilistic Calibration (Theorem 2)")
    ax2.grid(axis="x", alpha=0.25)

    fig.tight_layout()
    _save_fig(fig, fig_dir / "fig3_daily_and_prob")


def plot_fig4_mechanisms(
    daily_paths: dict[str, Any],
    macro_v2: dict[str, Any],
    fig_dir: Path,
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(12.0, 3.6))

    # Panel A: VIX OOS neural clock
    ax = axes[0]
    if "vol_log_VIXCLS" in daily_paths:
        p = daily_paths["vol_log_VIXCLS"]
        off = p["train_end_offset"]
        y = np.asarray(p["y"])
        dt = np.asarray(p["dt"])[: y.size]
        t = np.arange(y.size)
        ax.axvline(off, color="#475569", linestyle="--", linewidth=1.0)
        ax.plot(t, y, color="#1e293b", linewidth=0.8, alpha=0.85)
        ax.set_ylabel("log(CBOE VIX)", color="#1e293b")
        axr = ax.twinx()
        axr.plot(t, dt, color="#2563eb", linewidth=0.95, alpha=0.85)
        axr.axhline(1.0, color="#2563eb", linestyle=":", linewidth=0.8)
        axr.set_ylabel("Clock Speed dt_t", color="#2563eb")
        ax.set_xlabel("Trading Days (dashed = OOS start)")
        ax.set_title("(a) Daily VIX: Out-of-Sample Clock")
        ax.grid(alpha=0.2)

    # Panel B: Bitcoin bubble excursion + Pole-Cascade lam1 & tank
    ax = axes[1]
    if "bubble_CBBTCUSD" in daily_paths:
        p = daily_paths["bubble_CBBTCUSD"]
        off = p["train_end_offset"]
        y = np.asarray(p["y"])
        l1 = np.asarray(p["lam1"])[: y.size]
        tk = np.asarray(p["tank"])[: y.size]
        t = np.arange(y.size)
        ax.axvline(off, color="#475569", linestyle="--", linewidth=1.0)
        ax.plot(t, y, color="#334155", linewidth=0.8, alpha=0.75)
        ax.set_ylabel("log(BTC) - EMA250", color="#334155")
        axr = ax.twinx()
        axr.plot(t, l1, color="#0f766e", linewidth=1.0, label="Pole lam1_t")
        axr.plot(t, tk, color="#d97706", linewidth=0.85, linestyle="--", label="Tank E_t")
        axr.axhline(1.0, color="#dc2626", linestyle=":", linewidth=0.9)
        axr.set_ylabel("Pole / Tank", color="#0f766e")
        axr.legend(loc="lower left", fontsize=7.2)
        ax.set_xlabel("Trading Days (dashed = OOS start)")
        ax.set_title("(b) Daily Bitcoin: Pole & Tank")
        ax.grid(alpha=0.2)

    # Panel C: Quarterly macro US/CHL/BRA learned clock peaking in 2020Q2
    ax = axes[2]
    for code, col, lbl in (("US", "#2563eb", "United States"), ("CHL", "#0f766e", "Chile"), ("BRA", "#d97706", "Brazil")):
        cw = macro_v2[code]["diagnostics"]["clock_warped_full_2023q4"]
        qs = cw["quarters"]
        dts = cw["dts"]
        # Align on 2005Q1..2023Q3
        keep = [(q, d) for q, d in zip(qs, dts, strict=True) if q >= "2005Q1"]
        ax.plot(range(len(keep)), [d for _, d in keep], color=col, linewidth=1.3, label=lbl)
    ax.axhline(1.0, color="#334155", linestyle="--", linewidth=0.8)
    ax.set_xticks([0, 20, 40, 61, 74])
    ax.set_xticklabels(["2005", "2010", "2015", "2020Q2", "2023"], fontsize=7.8)
    ax.set_ylabel("Internal Clock Speed dt_t")
    ax.set_xlabel("Quarter")
    ax.set_title("(c) Macro Economic Clock (3 Countries)")
    ax.legend(loc="upper left", fontsize=7.4)
    ax.grid(alpha=0.2)

    fig.tight_layout()
    _save_fig(fig, fig_dir / "fig4_mechanisms")


def plot_fig5_macro_decomposition(macro_ctrl: dict[str, Any], fig_dir: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(11.4, 3.6), sharey=True)
    wins = [
        ("crisis_recovery", "Crisis\n08-14"),
        ("calm_expansion", "Calm\n15-19"),
        ("checking_excl_covid", "Check\nExcl. Cov"),
        ("checking_all", "Check\nAll"),
        ("full_excl_covid", "Full\n08-23"),
    ]
    x = np.arange(len(wins))
    w = 0.34
    titles = {"US": "United States", "CHL": "Chile", "BRA": "Brazil"}
    for ax, c in zip(axes, ("US", "CHL", "BRA"), strict=True):
        cd = macro_ctrl[c]["comparisons"]
        st = [cd["pole_ar_uni_static_vs_bvar4"][wk]["mean_core_rmse_ratio"] for wk, _ in wins]
        mv = [cd["pole_moving_ar_uni_vs_bvar4"][wk]["mean_core_rmse_ratio"] for wk, _ in wins]
        nest = [
            (cd["pole_moving_ar_uni_vs_uni_static_nested"][wk]["mean_core_rmse_ratio"] - 1.0)
            * 100.0
            for wk, _ in wins
        ]
        ax.axhline(1.0, color="#1e293b", linestyle="--", linewidth=0.95, label="Rolling BVAR(4)")
        ax.bar(x - w / 2, st, width=w, color="#64748b", label="Pole Static Uni")
        ax.bar(x + w / 2, mv, width=w, color="#0f766e", label="Pole-Moving Uni")
        for i, d_pct in enumerate(nest):
            col = "#047857" if d_pct < 0 else "#b91c1c"
            ax.text(
                x[i],
                max(st[i], mv[i]) + 0.015,
                f"{d_pct:+.1f}%",
                ha="center",
                va="bottom",
                fontsize=7.6,
                color=col,
                fontweight="bold",
            )
        ax.set_title(titles[c])
        ax.set_xticks(x)
        ax.set_xticklabels([lbl for _, lbl in wins], fontsize=7.6)
        ax.set_ylim(0.75, 1.22)
        ax.grid(axis="y", alpha=0.25)
    axes[0].set_ylabel("Mean 4-Target RMSE / BVAR(4)")
    axes[0].legend(loc="lower left", fontsize=7.4)
    fig.tight_layout()
    _save_fig(fig, fig_dir / "fig5_macro_decomposition")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--macro-v1-dir", required=True)
    parser.add_argument("--macro-v2-dir", required=True)
    parser.add_argument("--macro-control", required=True)
    parser.add_argument("--diverse-v2", nargs="+", required=True)
    parser.add_argument("--diverse-v3", nargs="+", required=True)
    parser.add_argument("--daily-cap94", required=True)
    parser.add_argument("--daily-cap995", required=True)
    parser.add_argument("--daily-v3", required=True)
    parser.add_argument("--daily-v3-paths", required=True)
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    fig_dir = out_dir / "figures"
    tab_dir = out_dir / "tables"
    fig_dir.mkdir(parents=True, exist_ok=True)
    tab_dir.mkdir(parents=True, exist_ok=True)

    macro_v1 = {
        c: json.loads((Path(args.macro_v1_dir) / f"{c.lower()}_benchmark.json").read_text())
        for c in ("US", "CHL", "BRA")
    }
    macro_v2 = {
        c: json.loads((Path(args.macro_v2_dir) / f"{c.lower()}_benchmark.json").read_text())
        for c in ("US", "CHL", "BRA")
    }
    macro_ctrl = json.loads(Path(args.macro_control).read_text())

    div_v2 = []
    for p in args.diverse_v2:
        div_v2.extend(json.loads(Path(p).read_text())["records"])
    div_v3 = []
    for p in args.diverse_v3:
        div_v3.extend(json.loads(Path(p).read_text())["records"])
    div_all = merge_records_v2_v3(div_v2, div_v3)
    active_1000 = [
        r
        for r in div_all
        if max(r["scores"]["ar1"]["rmse"] or 0.0, r["scores"]["naive_last"]["rmse"] or 0.0) > 1e-8
    ]

    daily_cap94 = json.loads(Path(args.daily_cap94).read_text())["records"]
    daily_cap995 = json.loads(Path(args.daily_cap995).read_text())["records"]
    daily_v3 = json.loads(Path(args.daily_v3).read_text())["records"]
    daily_merged = merge_records_v2_v3(daily_cap995, daily_v3)
    daily_paths = json.loads(Path(args.daily_v3_paths).read_text())

    # Generate all 5 publication figures
    plot_fig1_stability_gap(macro_v1, macro_v2, active_1000, fig_dir)
    plot_fig2_1000_series_forest(active_1000, fig_dir)
    plot_fig3_daily_and_prob(daily_merged, daily_cap94, active_1000, fig_dir)
    plot_fig4_mechanisms(daily_paths, macro_v2, fig_dir)
    plot_fig5_macro_decomposition(macro_ctrl, fig_dir)

    # Compute complete metrics dictionary
    all_models_11 = (
        ("naive_last", "Naive Persistence"),
        ("ar1", "AR(1) Ridge"),
        ("ar4", "AR(4) Ridge"),
        ("hurwitz_static", "Hurwitz Static (Free $Q$)"),
        ("clock_warped_ar", "Clock-Warped AR (Free $Q$)"),
        ("hurwitz_euclid_static", "Hurwitz Static ($Q{=}I$, Thm.~3)"),
        ("clock_warped_euclid", "Clock-Warped AR ($Q{=}I$, Thm.~3)"),
        ("pole_static", "Direct Pole Static ($\\ell_1$-JSR, Thm.~6a)"),
        ("pole_moving_ar", "Direct Pole-Moving ($\\ell_1$-JSR, Thm.~6a)"),
        ("pole_moving_frozen_schur", "Direct Frozen-Schur (v1)"),
        ("pole_cascade_static", "Pole-Cascade Static (Thm.~6b)"),
        ("pole_cascade_ar", "Pole-Cascade AR (Thm.~6b)"),
    )

    def _summarize_suite(recs: list[dict[str, Any]]) -> dict[str, Any]:
        models_out = {}
        for mk, _ in all_models_11:
            blow = sum(1 for r in recs if r["scores"][mk]["is_blowup"])
            mases = [r["scores"][mk]["mase"] for r in recs if np.isfinite(r["scores"][mk]["mase"])]
            models_out[mk] = {
                "blowups": blow,
                "median_mase": float(np.median(mases)),
                "vs_ar1": paired_ratio_stats(recs, mk, "ar1"),
                "vs_ar4": paired_ratio_stats(recs, mk, "ar4"),
            }
        # Probabilistic 1-step OOS summary
        prob_keys = ("oos_nll", "oos_tail10_nll", "oos_winkler90", "oos_tail10_winkler90")
        prob_out = {}
        for pk in prob_keys:
            va = np.array([r["probabilistic_1step"]["clock_warped_euclid"][pk] for r in recs])
            vb = np.array([r["probabilistic_1step"]["hurwitz_euclid_static"][pk] for r in recs])
            prob_out[pk] = paired_diff_stats(va, vb)
            prob_out[pk]["cw_median"] = float(np.median(va))
            prob_out[pk]["st_median"] = float(np.median(vb))
        cov_cw = np.array([r["probabilistic_1step"]["clock_warped_euclid"]["oos_cov90"] for r in recs])
        cov_st = np.array(
            [r["probabilistic_1step"]["hurwitz_euclid_static"]["oos_cov90"] for r in recs]
        )
        prob_out["cov90"] = {
            "cw_mean_pct": float(np.mean(cov_cw) * 100.0),
            "st_mean_pct": float(np.mean(cov_st) * 100.0),
        }
        return {
            "n_series": len(recs),
            "models": models_out,
            "nested": {
                "clock_euclid_vs_static": paired_ratio_stats(
                    recs, "clock_warped_euclid", "hurwitz_euclid_static"
                ),
                "clock_euclid_vs_static_h1": paired_ratio_stats(
                    recs, "clock_warped_euclid", "hurwitz_euclid_static", hk="h1"
                ),
                "pole_cascade_vs_static": paired_ratio_stats(
                    recs, "pole_cascade_ar", "pole_cascade_static"
                ),
                "pole_cascade_vs_static_h1": paired_ratio_stats(
                    recs, "pole_cascade_ar", "pole_cascade_static", hk="h1"
                ),
                "pole_cascade_vs_direct_l1": paired_ratio_stats(
                    recs, "pole_cascade_ar", "pole_moving_ar"
                ),
                "pole_direct_vs_static": paired_ratio_stats(recs, "pole_moving_ar", "pole_static"),
            },
            "probabilistic": prob_out,
            "clock_oos_shock_corr": {
                "median": float(
                    np.median([r["diagnostics"]["clock_warped_euclid"]["oos_shock_dt_corr"] for r in recs])
                ),
                "pos_pct": float(
                    np.mean(
                        [r["diagnostics"]["clock_warped_euclid"]["oos_shock_dt_corr"] > 0.0 for r in recs]
                    )
                    * 100.0
                ),
            },
            "cascade_pole_audit": {
                "max_abs_lam1": float(
                    max(
                        r["diagnostics"]["pole_cascade_ar"].get(
                            "oos_max_abs_lam1", r["diagnostics"]["pole_cascade_ar"]["path_max_abs_lam1"]
                        )
                        for r in recs
                    )
                ),
                "crossing_gt1_count": sum(
                    1
                    for r in recs
                    if r["diagnostics"]["pole_cascade_ar"].get(
                        "oos_max_abs_lam1", r["diagnostics"]["pole_cascade_ar"]["path_max_abs_lam1"]
                    )
                    > 1.0
                ),
                "min_tank": float(
                    min(
                        r["diagnostics"]["pole_cascade_ar"].get(
                            "oos_min_tank", r["diagnostics"]["pole_cascade_ar"]["path_min_tank"]
                        )
                        for r in recs
                    )
                ),
            },
        }

    # Dataset-level breakdown for active_1000
    by_ds_out = {}
    for ds in sorted({r["meta"]["dataset"] for r in active_1000}):
        sub = [r for r in active_1000 if r["meta"]["dataset"] == ds]
        by_ds_out[ds] = {
            "n": len(sub),
            "clock_euclid_vs_static": paired_ratio_stats(
                sub, "clock_warped_euclid", "hurwitz_euclid_static"
            ),
            "clock_euclid_vs_ar1": paired_ratio_stats(sub, "clock_warped_euclid", "ar1"),
            "pole_cascade_vs_static": paired_ratio_stats(
                sub, "pole_cascade_ar", "pole_cascade_static"
            ),
            "pole_cascade_vs_ar1": paired_ratio_stats(sub, "pole_cascade_ar", "ar1"),
        }

    paper_metrics = {
        "monash_925": _summarize_suite(active_1000),
        "monash_by_dataset": by_ds_out,
        "daily_42": _summarize_suite(daily_merged),
        "daily_42_cap94_pole_vs_ar1": paired_ratio_stats(daily_cap94, "pole_moving_ar", "ar1"),
        "macro_control": macro_ctrl,
    }
    (out_dir / "paper_metrics.json").write_text(
        json.dumps(paper_metrics, indent=2, sort_keys=True), encoding="utf-8"
    )

    # Generate LaTeX Table 1: Main 925-series Monash + 42-series Daily Financial Comparison
    t1_lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Full-corpus comparison across 925 active Monash public series ($H{=}8$, 5 rolling origins) and 42 long daily financial and cryptocurrency series ($H{=}10$, 30 origins). Blow-ups count series with RMSE $>5\times$ the better of AR(1) and persistence.}",
        r"\label{tab:main_results}",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{4.5pt}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{lrrrrrrr}",
        r"\toprule",
        r" & \multicolumn{4}{c}{Monash Public Suite ($N{=}925$)} & \multicolumn{3}{c}{Daily Markets ($N{=}42$)} \\",
        r"\cmidrule(lr){2-5} \cmidrule(lr){6-8}",
        r"Model & Blow-ups & Med.\ MASE & Med.\ / AR(1) & 99th / AR(1) & Blow-ups & Med.\ / AR(1) & Win AR(1) \\",
        r"\midrule",
    ]
    for mk, lbl in all_models_11:
        m1 = paper_metrics["monash_925"]["models"][mk]
        d1 = paper_metrics["daily_42"]["models"][mk]
        t1_lines.append(
            f"{lbl} & {m1['blowups']} & {m1['median_mase']:.3f} & "
            f"{m1['vs_ar1']['median_pct']:+.2f}\\% & {m1['vs_ar1']['p99_ratio']:.2f}$\\times$ & "
            f"{d1['blowups']} & {d1['vs_ar1']['median_pct']:+.2f}\\% & {d1['vs_ar1']['win_pct']:.1f}\\% \\\\"
        )
    t1_lines.extend([r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table}"])
    (tab_dir / "tab_main_results.tex").write_text("\n".join(t1_lines) + "\n", encoding="utf-8")

    # Generate LaTeX Table 2: Strictly Paired Nested Ablations + Probabilistic Calibration
    def _fp(p: float) -> str:
        return r"$<10^{-4}$" if p < 1e-4 else f"{p:.4f}"

    mn = paper_metrics["monash_925"]["nested"]
    dn = paper_metrics["daily_42"]["nested"]
    mp = paper_metrics["monash_925"]["probabilistic"]
    dp = paper_metrics["daily_42"]["probabilistic"]
    t2_lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Strictly paired nested ablations (neural mechanism on versus identical static twin off) and out-of-sample probabilistic calibration (subordinated clock variance $\Delta t_t \hat{s}^2$ versus constant variance $\hat{s}^2$). Negative values favour the active neural model.}",
        r"\label{tab:nested_and_prob}",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{5pt}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{llrrrr}",
        r"\toprule",
        r"Suite & Paired Comparison & Median $\Delta$ & 95\% Boot.\ CI & Win Rate & Wilcoxon $p$ \\",
        r"\midrule",
        f"Monash (925) & Clock ($Q{{=}}I$) vs Static ($h{{=}}1$) & {mn['clock_euclid_vs_static_h1']['median_pct']:+.2f}\\% & [{mn['clock_euclid_vs_static_h1']['ci_lo_pct']:+.2f}\\%, {mn['clock_euclid_vs_static_h1']['ci_hi_pct']:+.2f}\\%] & {mn['clock_euclid_vs_static_h1']['win_pct']:.1f}\\% & {_fp(mn['clock_euclid_vs_static_h1']['p_wilcoxon'])} \\\\",
        f"Monash (925) & Clock ($Q{{=}}I$) vs Static ($h{{=}}1..8$) & {mn['clock_euclid_vs_static']['median_pct']:+.2f}\\% & [{mn['clock_euclid_vs_static']['ci_lo_pct']:+.2f}\\%, {mn['clock_euclid_vs_static']['ci_hi_pct']:+.2f}\\%] & {mn['clock_euclid_vs_static']['win_pct']:.1f}\\% & {_fp(mn['clock_euclid_vs_static']['p_wilcoxon'])} \\\\",
        f"Monash (925) & Pole-Cascade vs Static ($h{{=}}1$) & {mn['pole_cascade_vs_static_h1']['median_pct']:+.2f}\\% & [{mn['pole_cascade_vs_static_h1']['ci_lo_pct']:+.2f}\\%, {mn['pole_cascade_vs_static_h1']['ci_hi_pct']:+.2f}\\%] & {mn['pole_cascade_vs_static_h1']['win_pct']:.1f}\\% & {_fp(mn['pole_cascade_vs_static_h1']['p_wilcoxon'])} \\\\",
        f"Monash (925) & Pole-Cascade vs Static ($h{{=}}1..8$) & {mn['pole_cascade_vs_static']['median_pct']:+.2f}\\% & [{mn['pole_cascade_vs_static']['ci_lo_pct']:+.2f}\\%, {mn['pole_cascade_vs_static']['ci_hi_pct']:+.2f}\\%] & {mn['pole_cascade_vs_static']['win_pct']:.1f}\\% & {_fp(mn['pole_cascade_vs_static']['p_wilcoxon'])} \\\\",
        f"Monash (925) & Clock OOS NLL vs Static (nats) & {mp['oos_nll']['median_diff']:+.4f} & [{mp['oos_nll']['ci_lo']:+.4f}, {mp['oos_nll']['ci_hi']:+.4f}] & {mp['oos_nll']['win_pct']:.1f}\\% & {_fp(mp['oos_nll']['p_wilcoxon'])} \\\\",
        f"Monash (925) & Clock 90\\% Winkler vs Static & {mp['oos_winkler90']['median_diff']:+.4f} & [{mp['oos_winkler90']['ci_lo']:+.4f}, {mp['oos_winkler90']['ci_hi']:+.4f}] & {mp['oos_winkler90']['win_pct']:.1f}\\% & {_fp(mp['oos_winkler90']['p_wilcoxon'])} \\\\",
        r"\midrule",
        f"Daily (42) & Clock ($Q{{=}}I$) vs Static ($h{{=}}1..10$) & {dn['clock_euclid_vs_static']['median_pct']:+.2f}\\% & [{dn['clock_euclid_vs_static']['ci_lo_pct']:+.2f}\\%, {dn['clock_euclid_vs_static']['ci_hi_pct']:+.2f}\\%] & {dn['clock_euclid_vs_static']['win_pct']:.1f}\\% & {_fp(dn['clock_euclid_vs_static']['p_wilcoxon'])} \\\\",
        f"Daily (42) & Pole-Cascade vs Static ($h{{=}}1..10$) & {dn['pole_cascade_vs_static']['median_pct']:+.2f}\\% & [{dn['pole_cascade_vs_static']['ci_lo_pct']:+.2f}\\%, {dn['pole_cascade_vs_static']['ci_hi_pct']:+.2f}\\%] & {dn['pole_cascade_vs_static']['win_pct']:.1f}\\% & {_fp(dn['pole_cascade_vs_static']['p_wilcoxon'])} \\\\",
        f"Daily (42) & Pole-Cascade vs Direct $\\ell_1$-JSR & {dn['pole_cascade_vs_direct_l1']['median_pct']:+.2f}\\% & [{dn['pole_cascade_vs_direct_l1']['ci_lo_pct']:+.2f}\\%, {dn['pole_cascade_vs_direct_l1']['ci_hi_pct']:+.2f}\\%] & {dn['pole_cascade_vs_direct_l1']['win_pct']:.1f}\\% & {_fp(dn['pole_cascade_vs_direct_l1']['p_wilcoxon'])} \\\\",
        f"Daily (42) & Clock OOS NLL vs Static (nats) & {dp['oos_nll']['median_diff']:+.4f} & [{dp['oos_nll']['ci_lo']:+.4f}, {dp['oos_nll']['ci_hi']:+.4f}] & {dp['oos_nll']['win_pct']:.1f}\\% & {_fp(dp['oos_nll']['p_wilcoxon'])} \\\\",
        f"Daily (42) & Clock Top-10\\% Tail NLL (nats) & {dp['oos_tail10_nll']['median_diff']:+.4f} & [{dp['oos_tail10_nll']['ci_lo']:+.4f}, {dp['oos_tail10_nll']['ci_hi']:+.4f}] & {dp['oos_tail10_nll']['win_pct']:.1f}\\% & {_fp(dp['oos_tail10_nll']['p_wilcoxon'])} \\\\",
        f"Daily (42) & Clock 90\\% Winkler vs Static & {dp['oos_winkler90']['median_diff']:+.4f} & [{dp['oos_winkler90']['ci_lo']:+.4f}, {dp['oos_winkler90']['ci_hi']:+.4f}] & {dp['oos_winkler90']['win_pct']:.1f}\\% & {_fp(dp['oos_winkler90']['p_wilcoxon'])} \\\\",
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        r"\end{table}",
    ]
    (tab_dir / "tab_nested_and_prob.tex").write_text("\n".join(t2_lines) + "\n", encoding="utf-8")

    # Print crisp terminal readout of every key number for the paper
    print("=== V3 FULL PAPER METRICS ===")
    print("MONASH 925:")
    for mk, _ in all_models_11:
        m = paper_metrics["monash_925"]["models"][mk]
        print(
            f"  {mk:26s} blow={m['blowups']:2d} MASE={m['median_mase']:.4f} "
            f"vsAR1={m['vs_ar1']['median_pct']:+6.2f}% p99={m['vs_ar1']['p99_ratio']:6.2f}x"
        )
    print("MONASH 925 NESTED & PROB:")
    for k, v in mn.items():
        print(f"  {k:28s}: med={v['median_pct']:+.2f}% win={v['win_pct']:.1f}% p={v['p_wilcoxon']:.4g}")
    for pk in ("oos_nll", "oos_tail10_nll", "oos_winkler90"):
        v = mp[pk]
        print(f"  prob {pk:22s}: med={v['median_diff']:+.4f} win={v['win_pct']:.1f}% p={v['p_wilcoxon']:.4g}")

    print("\nDAILY 42:")
    for mk, _ in all_models_11:
        d = paper_metrics["daily_42"]["models"][mk]
        print(
            f"  {mk:26s} blow={d['blowups']:2d} MASE={d['median_mase']:.4f} "
            f"vsAR1={d['vs_ar1']['median_pct']:+6.2f}% winAR1={d['vs_ar1']['win_pct']:5.1f}%"
        )
    print("DAILY 42 NESTED & PROB:")
    for k, v in dn.items():
        print(f"  {k:28s}: med={v['median_pct']:+.2f}% win={v['win_pct']:.1f}% p={v['p_wilcoxon']:.4g}")
    for pk in ("oos_nll", "oos_tail10_nll", "oos_winkler90", "oos_tail10_winkler90"):
        v = dp[pk]
        print(f"  prob {pk:22s}: med={v['median_diff']:+.4f} win={v['win_pct']:.1f}% p={v['p_wilcoxon']:.4g}")
    print("DAILY 42 shock corr:", paper_metrics["daily_42"]["clock_oos_shock_corr"])
    print("DAILY 42 cascade pole audit:", paper_metrics["daily_42"]["cascade_pole_audit"])
    print("MONASH 925 cascade pole audit:", paper_metrics["monash_925"]["cascade_pole_audit"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
