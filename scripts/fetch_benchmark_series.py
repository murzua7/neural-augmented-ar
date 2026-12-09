"""Fetch ~1,000 diverse public real-world time series + ~40 long daily financial series.

Sources (100% public, keyless HTTPS, zero licensed data, zero >=2024 central-bank macro):
1. Official Monash Time Series Forecasting Archive on Zenodo (Godahewa et al., NeurIPS 2021):
   FRED-MD (monthly macro, ends 2019), M3 Monthly/Quarterly, M4 Daily/Weekly, Tourism Monthly,
   Electricity Hourly, Traffic Hourly, Weather Daily, NN5 Daily (banking), Solar 10-min/Hourly.
2. Official Federal Reserve Bank of St. Louis (FRED) public CSV endpoints (fredgraph.csv):
   Long daily financial volatility indices (VIX, VXN, OVX, GVZ, EVZ), credit & yield spreads
   (US HY, IG, CCC, Euro HY, 10Y-2Y, 10Y-3M, STLFSI4), equity/crypto/commodity/FX prices
   (NASDAQ, S&P 500, DJIA, Bitcoin, Ethereum, WTI Oil, Brent Oil, Natural Gas, major FX).

Every raw downloaded artifact is hashed with SHA-256 into `MANIFEST.tsv` before parsing.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import time
import urllib.request
import zipfile
from pathlib import Path
from typing import Any

import numpy as np

USER_AGENT = "neural-augmented-ar-research-fetch/1.0 (Oxford DPhil academic benchmark)"

# Monash Time Series Forecasting Repository Zenodo records (NeurIPS 2021)
MONASH_SOURCES: list[dict[str, Any]] = [
    {"name": "fred_md", "zenodo_id": 4654833, "domain": "Macro", "freq": "monthly", "target_n": 100},  # noqa: E501
    {
        "name": "m3_monthly",
        "zenodo_id": 4656298,
        "domain": "Finance_Macro_Micro",
        "freq": "monthly",
        "target_n": 130,
    },
    {
        "name": "m3_quarterly",
        "zenodo_id": 4656262,
        "domain": "Finance_Macro_Micro",
        "freq": "quarterly",
        "target_n": 70,
    },
    {
        "name": "m4_daily",
        "zenodo_id": 4656548,
        "domain": "M4_Daily_Finance_Micro",
        "freq": "daily",
        "target_n": 110,
    },
    {
        "name": "m4_weekly",
        "zenodo_id": 4656027,
        "domain": "M4_Weekly",
        "freq": "weekly",
        "target_n": 60,
    },
    {
        "name": "tourism_monthly",
        "zenodo_id": 4656096,
        "domain": "Tourism",
        "freq": "monthly",
        "target_n": 90,
    },
    {
        "name": "electricity_hourly",
        "zenodo_id": 4656140,
        "domain": "Energy_Electricity",
        "freq": "hourly",
        "target_n": 110,
    },
    {
        "name": "traffic_hourly",
        "zenodo_id": 4656132,
        "domain": "Transport_Traffic",
        "freq": "hourly",
        "target_n": 110,
    },
    {
        "name": "weather_daily",
        "zenodo_id": 4654822,
        "domain": "Climate_Weather",
        "freq": "daily",
        "target_n": 110,
    },
    {
        "name": "nn5_daily",
        "zenodo_id": 4656117,
        "domain": "Banking_Cash",
        "freq": "daily",
        "target_n": 100,
    },
    {
        "name": "solar_weekly",
        "zenodo_id": 4656151,
        "domain": "Energy_Solar",
        "freq": "weekly",
        "target_n": 60,
    },
    {
        "name": "solar_10min",
        "zenodo_id": 4656144,
        "domain": "Energy_Solar",
        "freq": "10min",
        "target_n": 80,
    },
    {
        "name": "pedestrian_counts",
        "zenodo_id": 4656626,
        "domain": "Urban_Pedestrian",
        "freq": "hourly",
        "target_n": 50,
    },
]

# Official keyless FRED daily/weekly financial & market series
FRED_DAILY_IDS: list[tuple[str, str, str]] = [
    ("VIXCLS", "Volatility_Index", "CBOE VIX Equity Volatility"),
    ("VXNCLS", "Volatility_Index", "CBOE Nasdaq-100 Volatility"),
    ("OVXCLS", "Volatility_Index", "CBOE Crude Oil Volatility"),
    ("GVZCLS", "Volatility_Index", "CBOE Gold Volatility"),
    ("EVZCLS", "Volatility_Index", "CBOE EuroCurrency Volatility"),
    ("BAMLH0A0HYM2", "Credit_Spread", "US High Yield OAS Spread"),
    ("BAMLC0A0CM", "Credit_Spread", "US Corporate IG OAS Spread"),
    ("BAMLH0A3HYC", "Credit_Spread", "US CCC & Lower HY OAS Spread"),
    ("BAMLHE00EHYIOAS", "Credit_Spread", "Euro High Yield OAS Spread"),
    ("T10Y2Y", "Yield_Spread", "US 10Y-2Y Treasury Spread"),
    ("T10Y3M", "Yield_Spread", "US 10Y-3M Treasury Spread"),
    ("STLFSI4", "Financial_Stress", "St. Louis Fed Financial Stress Index (Weekly)"),
    ("NASDAQCOM", "Equity_Price", "Nasdaq Composite Index"),
    ("SP500", "Equity_Price", "S&P 500 Index"),
    ("DJIA", "Equity_Price", "Dow Jones Industrial Average"),
    ("CBBTCUSD", "Crypto_Price", "Coinbase Bitcoin USD"),
    ("CBETHUSD", "Crypto_Price", "Coinbase Ethereum USD"),
    ("DCOILWTICO", "Commodity_Price", "WTI Crude Oil Spot Price"),
    ("DCOILBRENTEU", "Commodity_Price", "Brent Crude Oil Spot Price"),
    ("DHHNGSP", "Commodity_Price", "Henry Hub Natural Gas Spot Price"),
    ("DEXUSEU", "FX_Rate", "USD per EUR Exchange Rate"),
    ("DEXJPUS", "FX_Rate", "JPY per USD Exchange Rate"),
    ("DEXUSUK", "FX_Rate", "USD per GBP Exchange Rate"),
    ("DEXBZUS", "FX_Rate", "BRL per USD Exchange Rate"),
    ("DTWEXBGS", "FX_Rate", "Trade Weighted Broad USD Index"),
]


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _download_bytes(url: str, *, timeout: int = 90, retries: int = 3) -> bytes:
    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read()
        except Exception as exc:  # noqa: BLE001
            last_err = exc
            time.sleep(2.0 * (attempt + 1))
    assert last_err is not None
    raise last_err


def _download_to_file(
    url: str,
    dest: Path,
    manifest_rows: list[tuple[str, str, int, str]],
    *,
    timeout: int = 120,
) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists() or dest.stat().st_size == 0:
        raw = _download_bytes(url, timeout=timeout)
        dest.write_bytes(raw)
    digest = _sha256_file(dest)
    manifest_rows.append((dest.name, url, dest.stat().st_size, digest))
    return dest


def _clean_1d_series(
    vals: list[float | None],
    *,
    min_len: int = 56,
    max_len: int = 1024,
    max_missing_frac: float = 0.02,
) -> np.ndarray | None:
    """Trim outer missing values, linearly interpolate tiny gaps, reject constant/short series."""
    arr = np.array([np.nan if v is None else float(v) for v in vals], dtype=np.float64)
    finite = np.isfinite(arr)
    if not np.any(finite):
        return None
    idx_f = np.flatnonzero(finite)
    arr = arr[idx_f[0] : idx_f[-1] + 1]
    if arr.size < min_len:
        return None
    if arr.size > max_len:
        arr = arr[-max_len:]
    miss = ~np.isfinite(arr)
    if float(np.mean(miss)) > max_missing_frac:
        return None
    if np.any(miss):
        good = np.flatnonzero(~miss)
        bad = np.flatnonzero(miss)
        arr[bad] = np.interp(bad, good, arr[good])
    if not np.all(np.isfinite(arr)):
        return None
    if float(np.std(arr)) < 1e-8 or float(np.std(np.diff(arr))) < 1e-10:
        return None
    return arr


def _parse_tsf_bytes(
    raw_bytes: bytes,
    *,
    max_series_to_parse: int = 4000,
    min_len: int = 56,
    max_len: int = 1024,
) -> list[tuple[str, np.ndarray]]:
    """Parse a Monash `.tsf` text file (plain or inside a `.zip`) into `(name, float64 array)`."""
    if raw_bytes[:2] == b"PK":
        with zipfile.ZipFile(io.BytesIO(raw_bytes)) as zf:
            tsf_names = [n for n in zf.namelist() if n.lower().endswith(".tsf")]
            if not tsf_names:
                raise ValueError(f"Zip contained no .tsf file: {zf.namelist()[:5]}")
            text = zf.read(tsf_names[0]).decode("utf-8", errors="replace")
    else:
        text = raw_bytes.decode("utf-8", errors="replace")

    out: list[tuple[str, np.ndarray]] = []
    in_data = False
    for line in text.splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        if not in_data:
            if s.lower() == "@data":
                in_data = True
            continue
        parts = s.split(":")
        if len(parts) < 2:
            continue
        sname = parts[0].strip()
        val_str = parts[-1].strip()
        toks = val_str.split(",")
        vals: list[float | None] = []
        for tok in toks:
            t = tok.strip()
            if not t or t == "?":
                vals.append(None)
            else:
                try:
                    vals.append(float(t))
                except ValueError:
                    vals.append(None)
        cleaned = _clean_1d_series(vals, min_len=min_len, max_len=max_len)
        if cleaned is not None:
            out.append((sname, cleaned))
            if len(out) >= max_series_to_parse:
                break
    return out


def fetch_monash_source(
    src: dict[str, Any],
    raw_dir: Path,
    manifest_rows: list[tuple[str, str, int, str]],
) -> list[tuple[str, np.ndarray]]:
    """Query Zenodo API for record files, download primary archive, and parse `.tsf` series."""
    rec_id = src["zenodo_id"]
    api_url = f"https://zenodo.org/api/records/{rec_id}"
    meta = json.loads(_download_bytes(api_url, timeout=45).decode("utf-8"))
    files = meta.get("files", [])
    if not files:
        raise RuntimeError(f"Zenodo record {rec_id} returned no files.")
    # Prefer .zip or .tsf file
    chosen = None
    for f in files:
        key = str(f.get("key", ""))
        if key.lower().endswith((".zip", ".tsf")):
            chosen = f
            break
    if chosen is None:
        chosen = files[0]
    dl_url = chosen["links"]["self"]
    fname = f"monash_{src['name']}_{chosen['key']}"
    local_path = _download_to_file(dl_url, raw_dir / fname, manifest_rows, timeout=180)
    raw_bytes = local_path.read_bytes()
    return _parse_tsf_bytes(raw_bytes, max_series_to_parse=3500, min_len=56, max_len=1024)


def _parse_fred_csv(path: Path) -> tuple[list[str], np.ndarray]:
    """Parse official FRED `fredgraph.csv` into `(dates, float64 values)` skipping `.` missing."""
    dates: list[str] = []
    vals: list[float] = []
    with path.open("r", encoding="utf-8", errors="replace") as f:
        reader = csv.reader(f)
        header = next(reader, None)
        if not header or len(header) < 2:
            raise ValueError(f"Malformed FRED CSV: {path}")
        for row in reader:
            if len(row) < 2:
                continue
            d_str = row[0].strip()
            v_str = row[1].strip()
            if not v_str or v_str == ".":
                continue
            try:
                v = float(v_str)
            except ValueError:
                continue
            if np.isfinite(v):
                dates.append(d_str)
                vals.append(v)
    return dates, np.asarray(vals, dtype=np.float64)


def _causal_ema(x: np.ndarray, span: int) -> np.ndarray:
    """Strictly causal exponential moving average with decay `alpha = 2 / (span + 1)`."""
    alpha = 2.0 / float(span + 1)
    out = np.empty_like(x, dtype=np.float64)
    out[0] = x[0]
    for i in range(1, x.size):
        out[i] = (1.0 - alpha) * out[i - 1] + alpha * x[i]
    return out


def _realized_log_vol(log_ret: np.ndarray, window: int = 20) -> np.ndarray:
    """Strictly causal trailing `window`-day realized log-volatility."""
    n = log_ret.size
    rv = np.empty(n - window + 1, dtype=np.float64)
    sq = log_ret * log_ret
    cs = np.concatenate([[0.0], np.cumsum(sq)])
    mean_sq = (cs[window:] - cs[:-window]) / float(window)
    rv[:] = 0.5 * np.log(np.maximum(mean_sq, 1e-12))
    return rv


def build_daily_financial_suite(
    raw_dir: Path,
    out_dir: Path,
    manifest_rows: list[tuple[str, str, int, str]],
) -> dict[str, Any]:
    """Download FRED daily financial series and construct stationary risk/bubble/return suite."""
    fred_dir = raw_dir / "fred_daily"
    fred_dir.mkdir(parents=True, exist_ok=True)

    series_arrays: dict[str, np.ndarray] = {}
    series_meta: list[dict[str, Any]] = []

    fetched_raw: dict[str, tuple[list[str], np.ndarray, str, str]] = {}
    for fid, cat, desc in FRED_DAILY_IDS:
        url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={fid}"
        dest = fred_dir / f"{fid}.csv"
        try:
            _download_to_file(url, dest, manifest_rows, timeout=60)
            dates, vals = _parse_fred_csv(dest)
            if vals.size >= 800:
                fetched_raw[fid] = (dates, vals, cat, desc)
                print(f"  [FRED] {fid:16s}: {vals.size:6d} obs ({dates[0]}..{dates[-1]})")
            else:
                print(f"  [FRED] {fid:16s}: skipped (only {vals.size} obs)")
        except Exception as exc:  # noqa: BLE001
            print(f"  [FRED] {fid:16s}: FAILED ({exc})")

    def _add(
        sid: str,
        arr: np.ndarray,
        dates: list[str],
        *,
        category: str,
        transform: str,
        desc: str,
        source_id: str,
    ) -> None:
        if arr.size < 800 or not np.all(np.isfinite(arr)) or float(np.std(arr)) < 1e-8:
            return
        # Cap to last 6,000 trading days (~24 years) so every series has rich multi-crisis coverage
        if arr.size > 6000:
            arr = arr[-6000:]
            dates = dates[-6000:]
        series_arrays[sid] = arr.astype(np.float64)
        series_meta.append(
            {
                "series_id": sid,
                "source_id": source_id,
                "category": category,
                "transform": transform,
                "description": desc,
                "length": int(arr.size),
                "start_date": dates[0],
                "end_date": dates[-1],
            }
        )

    for fid, (dates, vals, cat, desc) in fetched_raw.items():
        if cat == "Volatility_Index":
            pos = vals > 0.0
            d_p = [d for d, ok in zip(dates, pos, strict=True) if ok]
            v_p = vals[pos]
            _add(
                f"vol_log_{fid}",
                np.log(v_p),
                d_p,
                category="Implied_Volatility",
                transform="log_level",
                desc=f"log({desc})",
                source_id=fid,
            )
        elif cat == "Credit_Spread":
            pos = vals > 0.0
            d_p = [d for d, ok in zip(dates, pos, strict=True) if ok]
            v_p = vals[pos]
            _add(
                f"spread_log_{fid}",
                np.log(v_p),
                d_p,
                category="Credit_Spread",
                transform="log_level",
                desc=f"log({desc})",
                source_id=fid,
            )
        elif cat in ("Yield_Spread", "Financial_Stress"):
            _add(
                f"stress_{fid}",
                vals,
                dates,
                category=cat,
                transform="level",
                desc=desc,
                source_id=fid,
            )
        elif cat in ("Equity_Price", "Crypto_Price", "Commodity_Price", "FX_Rate"):
            # Positive prices -> log prices -> bubble excursion, 20d realized vol, log-returns
            pos = vals > 0.0
            d_p = [d for d, ok in zip(dates, pos, strict=True) if ok]
            v_p = vals[pos]
            if v_p.size < 1000:
                continue
            lp = np.log(v_p)
            lr = 100.0 * np.diff(lp)
            d_lr = d_p[1:]

            # 1. Causal 250-day bubble excursion: log(P_t) - causal_EMA_250(log(P_t))
            ema250 = _causal_ema(lp, span=250)
            bub = lp[250:] - ema250[250:]
            _add(
                f"bubble_{fid}",
                bub,
                d_p[250:],
                category=f"Bubble_{cat.split('_')[0]}",
                transform="log_price_minus_causal_ema250",
                desc=f"Causal 250d Bubble Excursion: {desc}",
                source_id=fid,
            )

            # 2. Causal 20-day realized log-volatility
            rv20 = _realized_log_vol(lr, window=20)
            _add(
                f"rvol20_{fid}",
                rv20,
                d_lr[19:],
                category="Realized_Volatility",
                transform="log_rv20",
                desc=f"20d Realized Log-Vol: {desc}",
                source_id=fid,
            )

            # 3. Daily log-returns (for major equities, crypto, oil, gas, FX)
            if fid in (
                "NASDAQCOM",
                "SP500",
                "CBBTCUSD",
                "CBETHUSD",
                "DCOILWTICO",
                "DHHNGSP",
                "DEXUSEU",
                "DEXJPUS",
            ):
                _add(
                    f"ret_{fid}",
                    lr,
                    d_lr,
                    category="Daily_Returns",
                    transform="log_return_pct",
                    desc=f"Daily Log-Return (%): {desc}",
                    source_id=fid,
                )

    npz_path = out_dir / "daily_financial_suite.npz"
    meta_path = out_dir / "daily_financial_meta.json"
    np.savez_compressed(npz_path, **series_arrays)
    summary = {
        "n_series": len(series_meta),
        "series": series_meta,
    }
    meta_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved daily financial suite: {len(series_meta)} series -> {npz_path}")
    return summary


def build_diverse_1000_suite(
    raw_dir: Path,
    out_dir: Path,
    manifest_rows: list[tuple[str, str, int, str]],
    *,
    target_total: int = 1000,
    seed: int = 20261209,
) -> dict[str, Any]:
    """Download Monash public benchmark archives and sample `target_total` diverse series."""
    rng = np.random.default_rng(seed)
    monash_dir = raw_dir / "monash"
    monash_dir.mkdir(parents=True, exist_ok=True)

    pools: list[tuple[dict[str, Any], list[tuple[str, np.ndarray]]]] = []
    for src in MONASH_SOURCES:
        try:
            parsed = fetch_monash_source(src, monash_dir, manifest_rows)
            print(
                f"  [Monash] {src['name']:20s} ({src['domain']:22s}, {src['freq']:9s}): "
                f"parsed {len(parsed):4d} valid series"
            )
            if parsed:
                pools.append((src, parsed))
        except Exception as exc:  # noqa: BLE001
            print(f"  [Monash] {src['name']:20s}: FAILED ({exc})")

    if not pools:
        raise RuntimeError("Failed to download any Monash time-series datasets.")

    # Stratified allocation: take up to target_n per dataset, then trim or top up to target_total
    chosen_map: dict[str, list[tuple[str, np.ndarray]]] = {}
    remaining_map: dict[str, list[tuple[str, np.ndarray]]] = {}
    total_picked = 0

    for src, parsed in pools:
        idx = rng.permutation(len(parsed))
        k_take = min(src["target_n"], len(parsed))
        chosen_map[src["name"]] = [parsed[i] for i in idx[:k_take]]
        remaining_map[src["name"]] = [parsed[i] for i in idx[k_take:]]
        total_picked += k_take

    # If over target_total, trim proportionally; if under, top up from remaining pools round-robin
    if total_picked > target_total:
        # Trim largest pools first down to exact target_total
        excess = total_picked - target_total
        names_sorted = sorted(chosen_map.keys(), key=lambda nm: len(chosen_map[nm]), reverse=True)
        ptr = 0
        while excess > 0:
            nm = names_sorted[ptr % len(names_sorted)]
            if len(chosen_map[nm]) > 30:
                chosen_map[nm].pop()
                excess -= 1
            ptr += 1
    elif total_picked < target_total:
        deficit = target_total - total_picked
        pool_names = list(remaining_map.keys())
        progressed = True
        while deficit > 0 and progressed:
            progressed = False
            for nm in pool_names:
                if deficit <= 0:
                    break
                if remaining_map[nm]:
                    chosen_map[nm].append(remaining_map[nm].pop(0))
                    deficit -= 1
                    progressed = True

    src_by_name = {s["name"]: s for s in MONASH_SOURCES}
    series_arrays: dict[str, np.ndarray] = {}
    series_meta: list[dict[str, Any]] = []
    counter = 0

    for nm, items in chosen_map.items():
        src = src_by_name[nm]
        for orig_name, arr in items:
            sid = f"s{counter:04d}_{nm}_{orig_name}".replace("/", "_").replace(" ", "_")
            series_arrays[sid] = arr.astype(np.float64)
            series_meta.append(
                {
                    "series_id": sid,
                    "dataset": nm,
                    "orig_name": orig_name,
                    "domain": src["domain"],
                    "frequency": src["freq"],
                    "zenodo_id": src["zenodo_id"],
                    "length": int(arr.size),
                }
            )
            counter += 1

    npz_path = out_dir / "diverse_1000_suite.npz"
    meta_path = out_dir / "diverse_1000_meta.json"
    np.savez_compressed(npz_path, **series_arrays)

    domain_counts: dict[str, int] = {}
    for m in series_meta:
        domain_counts[m["dataset"]] = domain_counts.get(m["dataset"], 0) + 1
    summary = {
        "n_series": len(series_meta),
        "seed": seed,
        "counts_by_dataset": domain_counts,
        "series": series_meta,
    }
    meta_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved diverse 1000 suite: {len(series_meta)} series -> {npz_path}")
    for ds, cnt in sorted(domain_counts.items()):
        print(f"    {ds:22s}: {cnt:4d}")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--target-total", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=20261209)
    args = parser.parse_args()

    out_dir = Path(args.data_dir)
    raw_dir = out_dir / "raw"
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_dir.mkdir(parents=True, exist_ok=True)

    manifest_rows: list[tuple[str, str, int, str]] = []
    print("=== 1. Building Dedicated Long Daily Financial & Bubble Suite (FRED) ===")
    build_daily_financial_suite(raw_dir, out_dir, manifest_rows)

    print("=== 2. Building Diverse 1,000-Series Real-World Public Suite (Monash Zenodo) ===")
    build_diverse_1000_suite(
        raw_dir,
        out_dir,
        manifest_rows,
        target_total=args.target_total,
        seed=args.seed,
    )

    manifest_path = out_dir / "MANIFEST.tsv"
    lines = ["filename\turl\tbytes\tsha256"]
    for fn, url, sz, dig in manifest_rows:
        lines.append(f"{fn}\t{url}\t{sz}\t{dig}")
    manifest_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote SHA-256 manifest ({len(manifest_rows)} files) -> {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
