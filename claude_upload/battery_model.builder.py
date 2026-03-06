"""
builder.py
----------
Builds the canonical typical-year dataset used for forward simulation.

The typical year is a synthetic 5-minute time series for calendar year
2021 (non-leap, chosen as the canonical year).  Each slot is the mean
of all observed values at that (month, day, hour, minute [, weekday])
combination, using configurable lookback windows.

Updated (audit fix): pv_generation_kwh is now included in the output.
Without PV, the self-consumption (PV Buffer) scenario assumes zero
generation and produces unrealistic results.

Typical year columns:
    timestamp, spot_price_kwh, ev_kwh, non_ev_kwh, load_total_kwh,
    pv_generation_kwh
"""

from __future__ import annotations

import pandas as pd
from dataclasses import dataclass


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass
class TypicalYearConfig:
    price_years: int = 1           # Lookback for spot prices (1–5 years)
    ev_months: int = 4             # Lookback for EV load (months, EV only since Apr 2025)
    non_ev_years: int = 1          # Lookback for household load
    pv_years: int = 1              # Lookback for PV generation (new)
    include_dow: bool = True       # Include day-of-week in slot key
    canonical_year: int = 2021     # Non-leap reference year
    freq: str = "5min"


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _build_slot_keys(ts: pd.Series, include_dow: bool) -> pd.DataFrame:
    ts = pd.to_datetime(ts)
    out = pd.DataFrame({
        "month":  ts.dt.month,
        "day":    ts.dt.day,
        "hour":   ts.dt.hour,
        "minute": ts.dt.minute,
    })
    if include_dow:
        out["dow"] = ts.dt.dayofweek  # Monday=0
    return out


def _canonical_index(cfg: TypicalYearConfig) -> pd.DatetimeIndex:
    start = pd.Timestamp(cfg.canonical_year, 1, 1, 0, 5)  # end-of-interval 00:05
    end = pd.Timestamp(cfg.canonical_year, 12, 31, 23, 55)
    return pd.date_range(start, end, freq=cfg.freq)


def _filter_last_n_years(df: pd.DataFrame, ts_col: str, n_years: int) -> pd.DataFrame:
    ts = pd.to_datetime(df[ts_col])
    end = ts.max()
    start = end - pd.DateOffset(years=n_years)
    return df[(ts > start) & (ts <= end)].copy()


def _filter_last_n_months(df: pd.DataFrame, ts_col: str, n_months: int) -> pd.DataFrame:
    ts = pd.to_datetime(df[ts_col])
    end = ts.max()
    start = end - pd.DateOffset(months=n_months)
    return df[(ts > start) & (ts <= end)].copy()


def build_typical_series(
    df: pd.DataFrame,
    value_col: str,
    cfg: TypicalYearConfig,
    ts_col: str = "timestamp",
    window: str = "years",   # "years" or "months"
) -> pd.DataFrame:
    """Build a typical-year series for a single value column.

    Uses slot-based averaging: for each (month, day, hour, minute [, dow])
    combination, compute the mean of all observed values within the lookback
    window, then map onto the canonical 2021 index.

    A fallback without weekday key is applied if the full key produces more
    than 1% NaN slots (can happen for sparse EV data).
    """
    if window == "years":
        dfw = _filter_last_n_years(df, ts_col, cfg.price_years)
    elif window == "months":
        dfw = _filter_last_n_months(df, ts_col, cfg.ev_months)
    else:
        raise ValueError("window must be 'years' or 'months'")

    dfw = dfw[[ts_col, value_col]].copy()
    dfw[ts_col] = pd.to_datetime(dfw[ts_col])

    keys = _build_slot_keys(dfw[ts_col], cfg.include_dow)
    dfw = pd.concat([dfw, keys], axis=1)

    group_cols = ["month", "day", "hour", "minute"] + (["dow"] if cfg.include_dow else [])
    slot_mean = dfw.groupby(group_cols, as_index=False)[value_col].mean()

    # Build canonical index and map
    idx = _canonical_index(cfg)
    idx_keys = _build_slot_keys(pd.Series(idx), cfg.include_dow)
    idx_keys["timestamp"] = idx

    merged = idx_keys.merge(slot_mean, on=group_cols, how="left")

    # Fallback if include_dow created sparsity
    if cfg.include_dow and merged[value_col].isna().mean() > 0.01:
        slot_mean2 = dfw.groupby(["month", "day", "hour", "minute"], as_index=False)[value_col].mean()
        merged2 = idx_keys.merge(slot_mean2, on=["month", "day", "hour", "minute"], how="left",
                                 suffixes=("", "_nodow"))
        merged[value_col] = merged[value_col].fillna(merged2[value_col])

    merged[value_col] = merged[value_col].fillna(0.0)
    return merged[["timestamp", value_col]]


def build_typical_year(
    prices_5min: pd.DataFrame,
    truth_5min: pd.DataFrame,
    cfg: TypicalYearConfig,
) -> pd.DataFrame:
    """Build a canonical-year 5-minute typical dataset.

    Required columns:
        prices_5min : timestamp, spot_price_kwh
        truth_5min  : timestamp, ev_kwh, load_non_ev_kwh

    Optional (but strongly recommended) in truth_5min:
        pv_generation_kwh  — without this, PV column will be zero

    Output columns:
        timestamp, spot_price_kwh, ev_kwh, non_ev_kwh, load_total_kwh,
        pv_generation_kwh
    """
    p = prices_5min.copy()
    t = truth_5min.copy()

    # ---- Spot price ----
    cfg_price = TypicalYearConfig(**{**cfg.__dict__})
    price_typ = build_typical_series(p, "spot_price_kwh", cfg_price, window="years")

    # ---- EV load ----
    cfg_ev = TypicalYearConfig(**{**cfg.__dict__})
    ev_typ = build_typical_series(t, "ev_kwh", cfg_ev, window="months")

    # ---- Non-EV household load ----
    cfg_nev = TypicalYearConfig(**{**cfg.__dict__})
    cfg_nev.price_years = cfg.non_ev_years
    non_ev_col = "load_non_ev_kwh" if "load_non_ev_kwh" in t.columns else "non_ev_kwh"
    non_ev_typ = (
        build_typical_series(t, non_ev_col, cfg_nev, window="years")
        .rename(columns={non_ev_col: "non_ev_kwh"})
    )

    # ---- PV generation (NEW — audit gap fix) ----
    if "pv_generation_kwh" in t.columns:
        cfg_pv = TypicalYearConfig(**{**cfg.__dict__})
        cfg_pv.price_years = cfg.pv_years
        pv_typ = build_typical_series(t, "pv_generation_kwh", cfg_pv, window="years")
    else:
        import warnings
        warnings.warn(
            "truth_5min does not contain pv_generation_kwh.  "
            "PV column will be zero in the typical year dataset.  "
            "Self-consumption scenarios will produce unrealistic results.  "
            "Ensure build_interval_truth.py output includes pv_generation_kwh "
            "before running build_typical_year.",
            UserWarning,
            stacklevel=2,
        )
        idx = _canonical_index(cfg)
        pv_typ = pd.DataFrame({"timestamp": idx, "pv_generation_kwh": 0.0})

    # ---- Merge ----
    out = (
        price_typ
        .merge(ev_typ, on="timestamp", how="inner")
        .merge(non_ev_typ, on="timestamp", how="inner")
        .merge(pv_typ, on="timestamp", how="inner")
    )
    out["load_total_kwh"] = out["ev_kwh"] + out["non_ev_kwh"]

    # Column order
    return out[[
        "timestamp",
        "spot_price_kwh",
        "pv_generation_kwh",
        "ev_kwh",
        "non_ev_kwh",
        "load_total_kwh",
    ]]
