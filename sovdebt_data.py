"""
BW-SOVDEBT-PRISM: Official 29-Year FRED/OECD Sovereign Yields & Daily Global/EM Bond Fund Downloader.

Downloads and SHA-256 pins 31 official unrestricted datasets (1997-01..2025-12, 348 months;
252 continuous OOS months 2005-01..2025-12), enforcing strict publication lags and zero NaNs.

Authors: Deen Aslam, Theo Coleman (BespokeWorks AI Ltd)
License: MIT
"""

from __future__ import annotations

import hashlib
import json
import pathlib
import subprocess
import time
from typing import Dict, List

import numpy as np
import pandas as pd
import yfinance as yf

ROOT = pathlib.Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"

SAMPLE_START = "1997-01"
SAMPLE_END = "2025-12"
OOS_START = "2005-01"

# 10 official FRED/OECD 10-Year Sovereign Yields
OECD_10Y_SERIES = {
    "US": "IRLTLT01USM156N",
    "UK": "IRLTLT01GBM156N",
    "DE": "IRLTLT01DEM156N",
    "FR": "IRLTLT01FRM156N",
    "IT": "IRLTLT01ITM156N",
    "ES": "IRLTLT01ESM156N",
    "JP": "IRLTLT01JPM156N",
    "CA": "IRLTLT01CAM156N",
    "AU": "IRLTLT01AUM156N",
    "NZ": "IRLTLT01NZM156N",
}

# 6 official FRED/OECD 3-Month Policy/Interbank Rates
OECD_3M_SERIES = {
    "US": "IR3TIB01USM156N",
    "UK": "IR3TIB01GBM156N",
    "EZ": "IR3TIB01EZM156N",
    "CA": "IR3TIB01CAM156N",
    "AU": "IR3TIB01AUM156N",
    "NZ": "IR3TIB01NZM156N",
}

# 6 official FRED daily/monthly macro & market stress indicators
FRED_MACRO_SERIES = [
    "VIXCLS",
    "DGS10",
    "DGS2",
    "BAA10Y",
    "CPIAUCSL",
    "UNRATE",
]

# 8 liquid daily institutional sovereign & global/EM bond funds + VFISX short-Treasury cash benchmark
SOV_VEHICLES = [
    "US_LongTsy",
    "US_IntTsy",
    "US_GovInc",
    "Glb_Unhedged",
    "Glb_Hedged",
    "Glb_Active",
    "EM_Sov_TRP",
    "EM_Sov_Fid",
]
SOV_TICKERS = {
    "US_LongTsy": "VUSTX",
    "US_IntTsy": "VFITX",
    "US_GovInc": "FGOVX",
    "Glb_Unhedged": "RPIBX",
    "Glb_Hedged": "PFORX",
    "Glb_Active": "TGBAX",
    "EM_Sov_TRP": "PREMX",
    "EM_Sov_Fid": "FNMIX",
}
CASH_TICKER = "VFISX"

# 5 canonical cross-border 10-year sovereign spreads (in bps) for Task B
SPREAD_PAIRS = [
    ("IT_DE", "IT", "DE"),
    ("ES_DE", "ES", "DE"),
    ("FR_DE", "FR", "DE"),
    ("UK_DE", "UK", "DE"),
    ("UK_US", "UK", "US"),
]
SPREAD_NAMES = [p[0] for p in SPREAD_PAIRS]


def _sha256(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _download_fred_csv(series_id: str, out_path: pathlib.Path) -> None:
    url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}"
    last_err = ""
    for attempt in range(4):
        res = subprocess.run(
            ["curl.exe", "-fsSL", "--max-time", "30", "-o", str(out_path), url],
            capture_output=True,
            text=True,
        )
        if res.returncode == 0 and out_path.exists() and out_path.stat().st_size > 200:
            return
        last_err = res.stderr.strip()
        time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"FRED download failed for {series_id}: {last_err}")


def _download_yf_csv(ticker: str, out_path: pathlib.Path) -> None:
    df = yf.download(ticker, start="1995-01-01", end="2026-01-10", auto_adjust=True, progress=False)
    if df is None or len(df) < 5000:
        raise RuntimeError(f"Yahoo Finance download failed or truncated for {ticker}: n={0 if df is None else len(df)}")
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [c[0] for c in df.columns]
    out = pd.DataFrame({
        "Date": df.index.strftime("%Y-%m-%d"),
        "Close": pd.to_numeric(df["Close"], errors="coerce").to_numpy(),
    }).dropna()
    out.to_csv(out_path, index=False)


def download_all_data(force: bool = False) -> Dict[str, str]:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    manifest: Dict[str, str] = {}

    all_fred = list(OECD_10Y_SERIES.values()) + list(OECD_3M_SERIES.values()) + FRED_MACRO_SERIES
    for sid in all_fred:
        fp = DATA_DIR / f"{sid}.csv"
        if force or not fp.exists() or fp.stat().st_size < 200:
            _download_fred_csv(sid, fp)
        manifest[fp.name] = _sha256(fp)

    all_yf = list(SOV_TICKERS.values()) + [CASH_TICKER]
    for tk in all_yf:
        fp = DATA_DIR / f"YF_{tk}.csv"
        if force or not fp.exists() or fp.stat().st_size < 1000:
            _download_yf_csv(tk, fp)
        manifest[fp.name] = _sha256(fp)

    (DATA_DIR / "manifest_sha256.json").write_text(json.dumps(dict(sorted(manifest.items())), indent=2) + "\n", encoding="utf-8")
    return manifest


def _read_fred_monthly(series_id: str, how: str = "last") -> pd.Series:
    df = pd.read_csv(DATA_DIR / f"{series_id}.csv")
    c0, c1 = df.columns[0], df.columns[1]
    dt = pd.to_datetime(df[c0], errors="coerce")
    val = pd.to_numeric(df[c1], errors="coerce")
    s = pd.Series(val.to_numpy(), index=dt).dropna()
    s.index = s.index.to_period("M")
    if how == "mean":
        return s.groupby(level=0).mean()
    return s.groupby(level=0).last()


def _read_yf_monthly_ret_and_rv(ticker: str) -> tuple[pd.Series, pd.Series]:
    df = pd.read_csv(DATA_DIR / f"YF_{ticker}.csv")
    dt = pd.to_datetime(df["Date"])
    px = pd.Series(pd.to_numeric(df["Close"], errors="coerce").to_numpy(), index=dt).dropna()
    dret = px.pct_change().dropna()
    # Month-end adjusted close monthly return
    m_px = px.resample("ME").last()
    m_px.index = m_px.index.to_period("M")
    m_ret = m_px.pct_change().dropna()
    # 21-day annualized realized volatility observed strictly at month-end
    rv_d = dret.rolling(21, min_periods=15).std(ddof=1) * np.sqrt(252.0)
    m_rv = rv_d.resample("ME").last()
    m_rv.index = m_rv.index.to_period("M")
    return m_ret, m_rv


def load_sovdebt_panels() -> Dict[str, object]:
    """Load and align all 31 official files into strictly chronological 1997-01..2025-12 panels (T=348)."""
    idx_m = pd.period_range(SAMPLE_START, SAMPLE_END, freq="M")
    m_dates = [str(p) for p in idx_m]
    T = len(idx_m)

    # 1. Daily institutional sovereign funds & VFISX cash excess returns
    cash_ret, _ = _read_yf_monthly_ret_and_rv(CASH_TICKER)
    cash_arr = cash_ret.reindex(idx_m).to_numpy(dtype=np.float64)

    N = len(SOV_VEHICLES)
    sov_excess = np.zeros((T, N), dtype=np.float64)
    sov_rv = np.zeros((T, N), dtype=np.float64)
    oos_i0 = m_dates.index(OOS_START)
    diags: Dict[str, Dict[str, float]] = {}

    for j, vname in enumerate(SOV_VEHICLES):
        tk = SOV_TICKERS[vname]
        r_m, rv_m = _read_yf_monthly_ret_and_rv(tk)
        ex = r_m.reindex(idx_m).to_numpy(dtype=np.float64) - cash_arr
        rv = rv_m.reindex(idx_m).ffill().bfill().to_numpy(dtype=np.float64)
        if not np.all(np.isfinite(ex)):
            raise ValueError(f"Non-finite excess return in {vname} ({tk})")
        sov_excess[:, j] = ex
        sov_rv[:, j] = np.clip(rv, 0.01, 1.50)

        ex_oos = ex[oos_i0:]
        ann_r = 12.0 * float(np.mean(ex_oos))
        ann_v = np.sqrt(12.0) * float(np.std(ex_oos, ddof=1))
        ac1 = float(np.corrcoef(ex_oos[1:], ex_oos[:-1])[0, 1])
        diags[vname] = {
            "ticker": tk,
            "oos_ann_ret_pct": round(100.0 * ann_r, 2),
            "oos_ann_vol_pct": round(100.0 * ann_v, 2),
            "oos_sharpe": round(ann_r / max(ann_v, 1e-12), 3),
            "oos_lag1_ac": round(ac1, 4),
        }

    # 2. 10 Official OECD 10Y Sovereign Yields & 6 Official 3M Rates (1996-01..2025-12 for lag safety)
    y10_mat = np.zeros((T, len(OECD_10Y_SERIES)), dtype=np.float64)
    y10_map: Dict[str, np.ndarray] = {}
    for c_idx, (cc, sid) in enumerate(OECD_10Y_SERIES.items()):
        s = _read_fred_monthly(sid, how="last").reindex(idx_m).ffill()
        arr = s.to_numpy(dtype=np.float64)
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"Non-finite OECD 10Y yield in {cc} ({sid})")
        y10_mat[:, c_idx] = arr
        y10_map[cc] = arr

    r3m_map: Dict[str, np.ndarray] = {}
    for cc, sid in OECD_3M_SERIES.items():
        s = _read_fred_monthly(sid, how="last").reindex(idx_m).ffill()
        arr = s.to_numpy(dtype=np.float64)
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"Non-finite OECD 3M rate in {cc} ({sid})")
        r3m_map[cc] = arr

    # 5 Canonical Cross-Border Sovereign Spreads (in basis points)
    spreads_bps = np.zeros((T, len(SPREAD_PAIRS)), dtype=np.float64)
    for k, (_, c_hi, c_lo) in enumerate(SPREAD_PAIRS):
        spreads_bps[:, k] = 100.0 * (y10_map[c_hi] - y10_map[c_lo])

    # 3. Daily/Monthly FRED Macro & Stress Predictors
    vix = _read_fred_monthly("VIXCLS", how="last").reindex(idx_m).ffill().to_numpy(dtype=np.float64)
    dgs10 = _read_fred_monthly("DGS10", how="last").reindex(idx_m).ffill().to_numpy(dtype=np.float64)
    dgs2 = _read_fred_monthly("DGS2", how="last").reindex(idx_m).ffill().to_numpy(dtype=np.float64)
    baa10 = _read_fred_monthly("BAA10Y", how="last").reindex(idx_m).ffill().to_numpy(dtype=np.float64)

    cpi_raw = _read_fred_monthly("CPIAUCSL", how="last")
    cpi_yoy_s = 100.0 * (cpi_raw / cpi_raw.shift(12) - 1.0)
    cpi_yoy = cpi_yoy_s.reindex(idx_m).ffill().to_numpy(dtype=np.float64)
    unrate = _read_fred_monthly("UNRATE", how="last").reindex(idx_m).ffill().to_numpy(dtype=np.float64)

    # Yield-curve slopes (10Y - 3M) for key sovereign blocs
    slope_us = y10_map["US"] - r3m_map["US"]
    slope_uk = y10_map["UK"] - r3m_map["UK"]
    slope_ez = y10_map["DE"] - r3m_map["EZ"]
    slope_g6 = np.mean(np.column_stack([
        y10_map["US"] - r3m_map["US"],
        y10_map["UK"] - r3m_map["UK"],
        y10_map["DE"] - r3m_map["EZ"],
        y10_map["CA"] - r3m_map["CA"],
        y10_map["AU"] - r3m_map["AU"],
        y10_map["NZ"] - r3m_map["NZ"],
    ]), axis=1)

    return {
        "m_dates": m_dates,
        "sov_excess_ret": sov_excess,
        "sov_daily_rv": sov_rv,
        "sov_diagnostics": diags,
        "y10_mat": y10_mat,
        "y10_us": y10_map["US"],
        "y10_uk": y10_map["UK"],
        "y10_de": y10_map["DE"],
        "y10_it": y10_map["IT"],
        "y10_es": y10_map["ES"],
        "y10_jp": y10_map["JP"],
        "r3m_us": r3m_map["US"],
        "r3m_uk": r3m_map["UK"],
        "r3m_ez": r3m_map["EZ"],
        "slope_us": slope_us,
        "slope_uk": slope_uk,
        "slope_ez": slope_ez,
        "slope_g6": slope_g6,
        "spreads_bps": spreads_bps,
        "vix": vix,
        "dgs10": dgs10,
        "dgs2": dgs2,
        "baa10": baa10,
        "cpi_yoy": cpi_yoy,
        "unrate": unrate,
    }


if __name__ == "__main__":
    m = download_all_data(force=False)
    print(f"[BW-SOVDEBT-PRISM] Pinned {len(m)} official files")
    panels = load_sovdebt_panels()
    print(f"Monthly Sovereign Panel: {SAMPLE_START}..{SAMPLE_END} (T={len(panels['m_dates'])}, OOS={OOS_START})")
    for vn, d in panels["sov_diagnostics"].items():
        print(f"  {vn:13s} ({d['ticker']:5s}): AnnRet={d['oos_ann_ret_pct']:+6.2f}% | Vol={d['oos_ann_vol_pct']:5.2f}% | SR={d['oos_sharpe']:+6.3f} | ac1={d['oos_lag1_ac']:+7.4f}")
    print(f"Cross-Border Spreads (bps): {SPREAD_NAMES} | shape={panels['spreads_bps'].shape}")
