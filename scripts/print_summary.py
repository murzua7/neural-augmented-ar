"""Print complete multi-country comparison tables from benchmark JSON artifacts."""

from __future__ import annotations

import json
import sys
from pathlib import Path

MODELS = (
    "ar1_rolling",
    "ar4_rolling",
    "bvar4_covid_adj",
    "bvar4_frozen_2019",
    "hurwitz_var_static",
    "clock_warped_var",
    "clock_warped_var_frozen_2019",
    "pole_var_static",
    "pole_moving_ar_uni",
    "pole_moving_var",
    "pole_moving_var_frozen_2019",
)
WINDOWS = (
    "crisis_recovery",
    "calm_expansion",
    "checking_excl_covid",
    "checking_all",
    "full_excl_covid",
)


def main() -> int:
    rdir = Path(sys.argv[1])
    for code in ("us", "chl", "bra"):
        d = json.loads((rdir / f"{code}_benchmark.json").read_text(encoding="utf-8"))
        print(
            f"\n=== {code.upper()} (origins={d['n_origins']} "
            f"{d['first_origin']}..{d['last_origin']}, elapsed={d['elapsed_seconds']:.1f}s) ==="
        )
        cmp_b = d["comparisons"]["vs_bvar4_rolling"]
        cmp_f = d["comparisons"]["vs_bvar4_frozen_2019"]
        cw_nest = d["comparisons"]["clock_warped_vs_static_nested"]
        pm_nest = d["comparisons"]["pole_moving_vs_static_nested"]
        print("model                        " + " ".join(f"{w[:12]:>12s}" for w in WINDOWS))
        for m in MODELS:
            vals = " ".join(f"{cmp_b[m][w]['mean_core_rmse_ratio']:12.4f}" for w in WINDOWS)
            print(f"{m:28s} {vals}")
        print(
            "  Clock vs Hurwitz Static    "
            + " ".join(f"{(cw_nest[w]['mean_core_rmse_ratio'] - 1) * 100:+11.2f}%" for w in WINDOWS)
        )
        print(
            "  PoleMV vs Pole Static      "
            + " ".join(f"{(pm_nest[w]['mean_core_rmse_ratio'] - 1) * 100:+11.2f}%" for w in WINDOWS)
        )
        print(
            "  Frozen CW vs Frozen BVAR4  "
            + " ".join(
                f"{cmp_f['clock_warped_var_frozen_2019'][w]['mean_core_rmse_ratio']:12.4f}"
                for w in WINDOWS
            )
        )
        print(
            "  Frozen PM vs Frozen BVAR4  "
            + " ".join(
                f"{cmp_f['pole_moving_var_frozen_2019'][w]['mean_core_rmse_ratio']:12.4f}"
                for w in WINDOWS
            )
        )
        cw_full = d["diagnostics"]["clock_warped_full_2023q4"]
        cw_dt = cw_full["dts"]
        cw_qs = cw_full["quarters"]
        max_dt_i = max(range(len(cw_dt)), key=lambda i: cw_dt[i])
        min_dt_i = min(range(len(cw_dt)), key=lambda i: cw_dt[i])
        pm_full = d["diagnostics"]["pole_moving_full_2023q4"]
        print(
            f"  Clock dt: min={cw_dt[min_dt_i]:.3f} ({cw_qs[min_dt_i]}), "
            f"max={cw_dt[max_dt_i]:.3f} ({cw_qs[max_dt_i]}), "
            f"max Re(eig(G))={cw_full['max_eig_real']:.4f}"
        )
        print(
            f"  Poles: max|lam1|={pm_full['max_abs_lam1']:.4f}, "
            f"min_tank={pm_full['min_tank']:.4f}, max_tank={pm_full['max_tank']:.4f}"
        )
        for w in ("calm_expansion", "checking_excl_covid", "full_excl_covid"):
            print(f"  Per-var {w} vs Rolling BVAR4:")
            for m in (
                "ar1_rolling",
                "hurwitz_var_static",
                "clock_warped_var",
                "pole_var_static",
                "pole_moving_ar_uni",
                "pole_moving_var",
            ):
                rv = cmp_b[m][w]["rmse_ratio_by_variable"]
                dm = cmp_b[m][w]["dm_by_variable"]
                line = " | ".join(
                    f"{k[:4]}={rv[k]:.3f}(p={dm[k]['p_value']:.3f})" for k in rv
                )
                print(f"    {m:20s}: {line}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
