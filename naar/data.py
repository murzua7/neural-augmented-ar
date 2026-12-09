"""Strict public <= 2023Q4 quarterly macroeconomic panel loader.

Constructs aligned 5-variable stationary panels for the United States (US),
Chile (CHL), and Brazil (BRA) from public government statistical releases, and
hard-refuses any cutoff quarter >= 2024Q1 or any non-finite value.
"""

from __future__ import annotations

import csv
import json
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

#: Hard upper bound excluding locked post-sample data (>= 2024Q1).
MAX_ALLOWED_QUARTER: str = "2023Q4"
LOCKED_START_QUARTER: str = "2024Q1"

#: Five-variable stationary quarterly macroeconomic panel schema.
BENCHMARK_VAR_NAMES: tuple[str, ...] = (
    "real_gdp_growth",
    "consumption_growth",
    "cpi_inflation",
    "unemployment_rate",
    "policy_rate_q",
)

#: Four core scored macroeconomic target variables.
CORE_TARGET_NAMES: tuple[str, ...] = (
    "real_gdp_growth",
    "consumption_growth",
    "cpi_inflation",
    "unemployment_rate",
)

_QUARTER_RE = re.compile(r"^(\d{4})Q([1-4])$")


def quarter_index(quarter: str) -> int:
    """Convert canonical 'YYYYQ[1-4]' string to monotonic integer index."""
    match = _QUARTER_RE.match(quarter.strip())
    if not match:
        raise ValueError(f"Invalid quarter string {quarter!r}; expected 'YYYYQ[1-4]'.")
    return int(match.group(1)) * 4 + (int(match.group(2)) - 1)


def enforce_cutoff(cutoff_quarter: str) -> int:
    """Refuse any cutoff >= 2024Q1 at the data-reader boundary."""
    idx = quarter_index(cutoff_quarter)
    if idx >= quarter_index(LOCKED_START_QUARTER):
        raise ValueError(
            f"Refused cutoff_quarter={cutoff_quarter!r}: "
            f"locked post-sample >= {LOCKED_START_QUARTER}."
        )
    return idx


def reject_non_finite(values: np.ndarray | list[float], label: str) -> np.ndarray:
    """Convert to float64 numpy array and raise ValueError on any NaN or Inf."""
    arr = np.asarray(values, dtype=np.float64)
    if not np.all(np.isfinite(arr)):
        n_bad = int(np.sum(~np.isfinite(arr)))
        raise ValueError(f"Non-finite values detected in {label}: {n_bad} bad entries.")
    return arr


@dataclass(frozen=True)
class MacroPanel:
    """Stationary quarterly macroeconomic panel `[T, 5]` strictly capped at `cutoff_quarter`."""

    country: str
    cutoff_quarter: str
    quarters: tuple[str, ...]
    var_names: tuple[str, ...]
    values: np.ndarray  # [T, 5], float64


def read_fred_csv_quarterly(
    csv_path: Path | str,
    *,
    cutoff_quarter: str = MAX_ALLOWED_QUARTER,
    agg: str = "mean",
) -> tuple[tuple[str, ...], np.ndarray]:
    """Read a public FRED CSV aggregated to quarterly frequency, strictly `<= cutoff_quarter`."""
    if agg not in ("mean", "last"):
        raise ValueError(f"Unsupported aggregation {agg!r}.")
    path = Path(csv_path)
    if not path.is_file():
        raise FileNotFoundError(f"FRED CSV file not found: {path}")
    cutoff_idx = enforce_cutoff(cutoff_quarter)

    grouped: dict[str, list[float]] = defaultdict(list)
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle)
        header = next(reader, None)
        if header is None or len(header) < 2:
            raise ValueError(f"Malformed FRED CSV header in {path}: {header!r}")
        for row in reader:
            if len(row) < 2:
                continue
            raw_date = row[0].strip()
            raw_val = row[1].strip()
            if not raw_date or raw_val in ("", "."):
                continue
            parts = raw_date.split("-")
            if len(parts) != 3:
                raise ValueError(f"Unexpected FRED date {raw_date!r} in {path}.")
            year, month = int(parts[0]), int(parts[1])
            qtr = f"{year}Q{(month - 1) // 3 + 1}"
            if quarter_index(qtr) > cutoff_idx:
                continue
            val = float(raw_val)
            if not np.isfinite(val):
                raise ValueError(f"Non-finite FRED value {val!r} on {raw_date} in {path}.")
            grouped[qtr].append(val)

    if not grouped:
        raise ValueError(f"No valid FRED observations in {path} <= {cutoff_quarter}.")
    quarters = tuple(sorted(grouped.keys(), key=quarter_index))
    vals = [
        float(np.mean(grouped[q])) if agg == "mean" else float(grouped[q][-1])
        for q in quarters
    ]
    return quarters, reject_non_finite(vals, f"fred:{path.name}")


def read_oecd_qna_series(
    csv_path: Path | str,
    country: str,
    *,
    cutoff_quarter: str = MAX_ALLOWED_QUARTER,
    adjustment: str = "Y",
) -> tuple[tuple[str, ...], dict[str, np.ndarray]]:
    """Read seasonally adjusted OECD QNA expenditure series strictly `<= cutoff_quarter`."""
    path = Path(csv_path)
    if not path.is_file():
        raise FileNotFoundError(f"OECD QNA file not found: {path}")
    cutoff_idx = enforce_cutoff(cutoff_quarter)

    spec: dict[str, tuple[str, str, str]] = {
        "real_gdp": ("B1GQ", "S1", "L"),
        "nominal_gdp": ("B1GQ", "S1", "V"),
        "real_consumption": ("P3", "S1M", "L"),
        "real_govt_consumption": ("P3", "S13", "L"),
        "real_investment": ("P51G", "S1", "L"),
        "real_exports": ("P6", "S1", "L"),
        "real_imports": ("P7", "S1", "L"),
    }
    reverse_spec = {v: k for k, v in spec.items()}
    buckets: dict[str, dict[str, float]] = {k: {} for k in spec}

    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            if row.get("REF_AREA") != country:
                continue
            if row.get("ADJUSTMENT") != adjustment or row.get("TRANSFORMATION") != "N":
                continue
            if row.get("UNIT_MEASURE") != "XDC":
                continue
            key = (
                row.get("TRANSACTION", ""),
                row.get("SECTOR", ""),
                row.get("PRICE_BASE", ""),
            )
            sname = reverse_spec.get(key)
            if sname is None:
                continue
            qtr = row["TIME_PERIOD"].strip().replace("-", "")
            if quarter_index(qtr) > cutoff_idx:
                continue
            raw_val = row.get("OBS_VALUE", "").strip()
            if not raw_val:
                raise ValueError(f"Blank OBS_VALUE for {country} {sname} at {qtr}.")
            val = float(raw_val)
            if not np.isfinite(val):
                raise ValueError(f"Non-finite OBS_VALUE for {country} {sname} at {qtr}.")
            if qtr in buckets[sname]:
                raise ValueError(f"Duplicate OECD QNA row for {country} {sname} at {qtr}.")
            buckets[sname][qtr] = val

    common = tuple(
        sorted(set.intersection(*(set(m.keys()) for m in buckets.values())), key=quarter_index)
    )
    if not common:
        raise ValueError(f"No overlapping OECD QNA dates for {country!r} <= {cutoff_quarter}.")
    aligned = {
        name: reject_non_finite([buckets[name][q] for q in common], f"{country}.{name}")
        for name in spec
    }
    return common, aligned


def read_oecd_lfs_unemployment(
    csv_path: Path | str,
    country: str,
    *,
    cutoff_quarter: str = MAX_ALLOWED_QUARTER,
    adjustment: str = "Y",
) -> tuple[tuple[str, ...], np.ndarray]:
    """Read quarterly OECD LFS unemployment rate (%) strictly `<= cutoff_quarter`."""
    path = Path(csv_path)
    if not path.is_file():
        raise FileNotFoundError(f"OECD LFS unemployment file not found: {path}")
    cutoff_idx = enforce_cutoff(cutoff_quarter)
    bucket: dict[str, float] = {}

    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            if row.get("REF_AREA") != country:
                continue
            if row.get("FREQ") != "Q" or row.get("MEASURE") != "UNE_LF_M":
                continue
            if row.get("SEX") != "_T" or row.get("AGE") != "Y_GE15":
                continue
            if row.get("ADJUSTMENT") != adjustment:
                continue
            qtr = row["TIME_PERIOD"].strip().replace("-", "")
            if quarter_index(qtr) > cutoff_idx:
                continue
            raw_val = row.get("OBS_VALUE", "").strip()
            if not raw_val:
                continue
            val = float(raw_val)
            if not np.isfinite(val):
                raise ValueError(f"Non-finite OECD LFS unemployment for {country} at {qtr}.")
            bucket[qtr] = val

    if not bucket:
        raise ValueError(f"No OECD LFS unemployment rows for {country!r} <= {cutoff_quarter}.")
    ordered = tuple(sorted(bucket.keys(), key=quarter_index))
    return ordered, reject_non_finite([bucket[q] for q in ordered], f"oecd_lfs:{country}")


def read_bcb_sgs_quarterly(
    json_path: Path | str,
    *,
    cutoff_quarter: str = MAX_ALLOWED_QUARTER,
    require_complete_quarters: bool = True,
    agg: str = "mean",
) -> tuple[tuple[str, ...], np.ndarray]:
    """Read a public BCB SGS monthly JSON and aggregate to quarterly frequency `<= cutoff`."""
    if agg not in ("mean", "last", "compound_pct"):
        raise ValueError(f"Unsupported agg={agg!r}.")
    path = Path(json_path)
    if not path.is_file():
        raise FileNotFoundError(f"BCB SGS JSON file not found: {path}")
    cutoff_idx = enforce_cutoff(cutoff_quarter)

    records = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(records, list) or not records:
        raise ValueError(f"BCB SGS file {path} is empty or not a JSON list.")

    grouped: dict[str, list[tuple[int, float]]] = defaultdict(list)
    for rec in records:
        parts = str(rec["data"]).strip().split("/")
        if len(parts) != 3:
            raise ValueError(f"Unexpected BCB SGS date {rec['data']!r} in {path}.")
        month, year = int(parts[1]), int(parts[2])
        qtr = f"{year}Q{(month - 1) // 3 + 1}"
        if quarter_index(qtr) > cutoff_idx:
            continue
        val = float(str(rec["valor"]).replace(",", "."))
        if not np.isfinite(val):
            raise ValueError(f"Non-finite BCB SGS value {val!r} in {path}.")
        grouped[qtr].append((month, val))

    quarters: list[str] = []
    values: list[float] = []
    for qtr in sorted(grouped.keys(), key=quarter_index):
        obs_pairs = sorted(grouped[qtr], key=lambda item: item[0])
        if require_complete_quarters and len(obs_pairs) != 3:
            continue
        obs = [v for _, v in obs_pairs]
        quarters.append(qtr)
        if agg == "last":
            values.append(float(obs[-1]))
        elif agg == "compound_pct":
            values.append(float(np.prod([1.0 + v / 100.0 for v in obs]) - 1.0))
        else:
            values.append(float(np.mean(obs)))

    if not quarters:
        raise ValueError(f"No valid BCB SGS observations in {path} <= {cutoff_quarter}.")
    return tuple(quarters), reject_non_finite(values, f"bcb:{path.name}")


def _splice_brazil_unemployment(
    pnad_quarters: tuple[str, ...],
    pnad_values: np.ndarray,
    pme_quarters: tuple[str, ...] | None = None,
    pme_values: np.ndarray | None = None,
) -> tuple[tuple[str, ...], np.ndarray]:
    pnad_map = dict(zip(pnad_quarters, np.asarray(pnad_values, dtype=np.float64), strict=True))
    if pme_quarters is None or pme_values is None:
        ordered = tuple(sorted(pnad_map.keys(), key=quarter_index))
        return ordered, reject_non_finite([pnad_map[q] for q in ordered], "bra.unemp_pnad")
    pme_map = dict(zip(pme_quarters, np.asarray(pme_values, dtype=np.float64), strict=True))
    overlap = sorted(set(pnad_map.keys()) & set(pme_map.keys()), key=quarter_index)
    if not overlap:
        raise ValueError("Cannot splice Brazil PME onto PNAD: zero overlapping quarters.")
    ratio = float(np.mean([pnad_map[q] / max(pme_map[q], 1e-6) for q in overlap]))
    first_pnad_idx = min(quarter_index(q) for q in pnad_map)
    merged = dict(pnad_map)
    for q, val in pme_map.items():
        if quarter_index(q) < first_pnad_idx:
            merged[q] = float(val * ratio)
    ordered = tuple(sorted(merged.keys(), key=quarter_index))
    return ordered, reject_non_finite([merged[q] for q in ordered], "bra.unemp_spliced")


def _align_series(
    named_series: dict[str, tuple[tuple[str, ...], np.ndarray]],
) -> tuple[tuple[str, ...], dict[str, np.ndarray]]:
    maps = {
        name: dict(zip(qtrs, vals, strict=True))
        for name, (qtrs, vals) in named_series.items()
    }
    common = tuple(
        sorted(set.intersection(*(set(m.keys()) for m in maps.values())), key=quarter_index)
    )
    if not common:
        raise ValueError(f"No overlapping quarterly dates across {sorted(named_series)}.")
    aligned = {
        name: np.array([maps[name][q] for q in common], dtype=np.float64)
        for name in named_series
    }
    return common, aligned


def load_country_panel(
    country: str,
    *,
    public_dir: Path | str,
    bra_chl_dir: Path | str | None = None,
    cutoff_quarter: str = MAX_ALLOWED_QUARTER,
) -> MacroPanel:
    """Load stationary `[T, 5]` quarterly macro panel strictly `<= cutoff_quarter <= 2023Q4`.

    Aligns start dates, quarter grids, and float64 transformations consistently
    across all five macroeconomic variables for the requested country.
    """
    enforce_cutoff(cutoff_quarter)
    code = country.strip().upper()
    pdir = Path(public_dir)

    if code == "US":
        raw_macro = {
            "real_gdp": read_fred_csv_quarterly(
                pdir / "fred_us_gdpc1.csv", cutoff_quarter=cutoff_quarter
            ),
            "nominal_gdp": read_fred_csv_quarterly(
                pdir / "fred_us_gdp.csv", cutoff_quarter=cutoff_quarter
            ),
            "real_consumption": read_fred_csv_quarterly(
                pdir / "fred_us_pcecc96.csv", cutoff_quarter=cutoff_quarter
            ),
            "real_investment": read_fred_csv_quarterly(
                pdir / "fred_us_gpdic1.csv", cutoff_quarter=cutoff_quarter
            ),
            "cpi": read_fred_csv_quarterly(
                pdir / "fred_us_cpiaucsl.csv", cutoff_quarter=cutoff_quarter
            ),
            "unemployment_rate": read_fred_csv_quarterly(
                pdir / "fred_us_unrate.csv", cutoff_quarter=cutoff_quarter
            ),
            "policy_rate": read_fred_csv_quarterly(
                pdir / "fred_us_fedfunds.csv", cutoff_quarter=cutoff_quarter
            ),
            "debt_to_gdp": read_fred_csv_quarterly(
                pdir / "fred_us_debt_gdp.csv", cutoff_quarter=cutoff_quarter
            ),
            "npl_ratio": read_fred_csv_quarterly(
                pdir / "fred_us_npl.csv", cutoff_quarter=cutoff_quarter
            ),
        }
        qs, aligned = _align_series(raw_macro)
        cpi_inf = np.diff(np.log(aligned["cpi"]))
        rate_q = aligned["policy_rate"][1:] / 400.0
    elif code == "CHL":
        if bra_chl_dir is None:
            raise ValueError("bra_chl_dir is required to load Chile panel.")
        snap = Path(bra_chl_dir) / "2026-11-28"
        qna_q, qna = read_oecd_qna_series(
            snap / "oecd_qna_nat_bra_chl.csv", "CHL", cutoff_quarter=cutoff_quarter
        )
        unemp_q, unemp_v = read_oecd_lfs_unemployment(
            snap / "oecd_lfs_une_m_bra_chl.csv", "CHL", cutoff_quarter=cutoff_quarter
        )
        cpi_q, cpi_v = read_fred_csv_quarterly(
            pdir / "fred_chl_cpi.csv", cutoff_quarter=cutoff_quarter
        )
        rate_q_raw, rate_v = read_fred_csv_quarterly(
            pdir / "fred_chl_rate.csv", cutoff_quarter=cutoff_quarter
        )
        fx_q, fx_v = read_fred_csv_quarterly(
            pdir / "fred_chl_fx.csv", cutoff_quarter=cutoff_quarter
        )
        qs, aligned = _align_series(
            {
                "real_gdp": (qna_q, qna["real_gdp"]),
                "nominal_gdp": (qna_q, qna["nominal_gdp"]),
                "real_consumption": (qna_q, qna["real_consumption"]),
                "real_investment": (qna_q, qna["real_investment"]),
                "cpi": (cpi_q, cpi_v),
                "unemployment_rate": (unemp_q, unemp_v),
                "policy_rate": (rate_q_raw, rate_v),
                "fx_usd_clp": (fx_q, fx_v),
            }
        )
        cpi_inf = np.diff(np.log(aligned["cpi"]))
        rate_q = aligned["policy_rate"][1:] / 400.0
    elif code == "BRA":
        if bra_chl_dir is None:
            raise ValueError("bra_chl_dir is required to load Brazil panel.")
        snap = Path(bra_chl_dir) / "2026-11-28"
        qna_q, qna = read_oecd_qna_series(
            snap / "oecd_qna_nat_bra_chl.csv", "BRA", cutoff_quarter=cutoff_quarter
        )
        selic_q, selic_v = read_bcb_sgs_quarterly(
            snap / "bcb_bra_selic_monthly.json", cutoff_quarter=cutoff_quarter
        )
        ipca_q, ipca_v = read_bcb_sgs_quarterly(
            pdir / "bcb_bra_ipca.json", cutoff_quarter=cutoff_quarter, agg="compound_pct"
        )
        fx_q, fx_v = read_bcb_sgs_quarterly(
            pdir / "bcb_bra_fx.json", cutoff_quarter=cutoff_quarter
        )
        pnad_q, pnad_v = read_bcb_sgs_quarterly(
            snap / "bcb_bra_pnad_unemp.json",
            cutoff_quarter=cutoff_quarter,
            require_complete_quarters=False,
            agg="last",
        )
        pme_path = pdir / "bcb_bra_pme_unemp.json"
        if pme_path.is_file():
            pme_q, pme_v = read_bcb_sgs_quarterly(
                pme_path, cutoff_quarter=cutoff_quarter, require_complete_quarters=False
            )
            unemp_q, unemp_v = _splice_brazil_unemployment(pnad_q, pnad_v, pme_q, pme_v)
        else:
            unemp_q, unemp_v = _splice_brazil_unemployment(pnad_q, pnad_v)
        qs, aligned = _align_series(
            {
                "real_gdp": (qna_q, qna["real_gdp"]),
                "nominal_gdp": (qna_q, qna["nominal_gdp"]),
                "real_consumption": (qna_q, qna["real_consumption"]),
                "real_investment": (qna_q, qna["real_investment"]),
                "unemployment_rate": (unemp_q, unemp_v),
                "policy_rate": (selic_q, selic_v),
                "ipca_quarterly_compounded": (ipca_q, ipca_v),
                "fx_usd_brl": (fx_q, fx_v),
            }
        )
        cpi_inf = np.log1p(aligned["ipca_quarterly_compounded"][1:])
        rate_q = np.power(1.0 + np.maximum(aligned["policy_rate"][1:], -99.0) / 100.0, 0.25) - 1.0
    else:
        raise ValueError(f"Unsupported country code {country!r}; expected US, CHL, or BRA.")

    gdp_g = np.diff(np.log(aligned["real_gdp"]))
    cons_g = np.diff(np.log(aligned["real_consumption"]))
    unemp_raw = aligned["unemployment_rate"]
    unemp_dec = unemp_raw[1:] / 100.0 if float(np.mean(unemp_raw)) > 1.0 else unemp_raw[1:]

    mat = reject_non_finite(
        np.column_stack([gdp_g, cons_g, cpi_inf, unemp_dec, rate_q]),
        f"{code}.panel",
    )
    if mat.shape[0] < 12:
        raise ValueError(
            f"{code}: need at least 12 quarters <= {cutoff_quarter}, got {mat.shape[0]}."
        )
    return MacroPanel(
        country=code,
        cutoff_quarter=cutoff_quarter,
        quarters=qs[1:],
        var_names=BENCHMARK_VAR_NAMES,
        values=mat,
    )
