
from __future__ import annotations

import pandas as pd

def parse_datetime_series(s: pd.Series, dayfirst: bool = True) -> pd.Series:
    """
    Robust datetime parsing for Australian-style CSVs.
    Returns timezone-naive pandas datetime64[ns].
    """
    return pd.to_datetime(s, errors="coerce", dayfirst=dayfirst)

def ensure_monotonic_unique(df: pd.DataFrame, ts_col: str = "timestamp") -> pd.DataFrame:
    df = df.copy()
    df[ts_col] = pd.to_datetime(df[ts_col], errors="coerce")
    if df[ts_col].isna().any():
        bad = df[df[ts_col].isna()]
        raise ValueError(f"Found {len(bad)} rows with unparseable timestamps in column '{ts_col}'.")
    df = df.sort_values(ts_col)
    if df[ts_col].duplicated().any():
        dup = df[df[ts_col].duplicated(keep=False)].head(20)
        raise ValueError(f"Duplicate timestamps detected (showing up to 20):\n{dup}")
    return df

def expand_30min_energy_to_5min(df_30: pd.DataFrame, ts_col: str, energy_col: str) -> pd.DataFrame:
    """
    Expand an end-of-interval 30-minute energy series into 5-minute energy,
    by evenly distributing each 30-min value across the 6 constituent 5-min intervals.

    Assumptions:
      - ts_col timestamps represent END of the 30-min interval (e.g., 00:30 corresponds to 00:00-00:30)
      - energy_col is kWh per 30-min interval
    """
    df = df_30[[ts_col, energy_col]].copy()
    df[ts_col] = pd.to_datetime(df[ts_col], errors="coerce")
    df = df.dropna(subset=[ts_col])
    df = df.sort_values(ts_col).set_index(ts_col)

    # Build a complete 5-minute index over the observed range
    full_index = pd.date_range(df.index.min(), df.index.max(), freq="5min")

    # Forward-fill the 30-min energy value across the six 5-min slots, then divide by 6
    df5 = df.reindex(full_index).ffill()
    df5[energy_col] = df5[energy_col] / 6.0

    df5 = df5.reset_index().rename(columns={"index": ts_col})
    return df5
