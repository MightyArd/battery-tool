"""
io.py
-----
Data loading utilities for the battery model.

Supports both legacy CSV format and the new Parquet-based pipeline.

Canonical datasets (read from data/):
  interval_truth_5min.parquet  — ground truth (2024 actuals)
  typical_year_5min.parquet    — slot-averaged synthetic year (forward sim)

Both datasets must have 5-minute interval-end timestamps in AEST
(DST-neutral, i.e. no clocks forward/back — consistent with Jemena
and AEMO settlement conventions).
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Optional, Union

import pandas as pd


# ---------------------------------------------------------------------------
# Required and optional columns for each dataset
# ---------------------------------------------------------------------------

_TRUTH_REQUIRED = {
    "timestamp",
    "grid_import_kwh",
    "grid_export_kwh",
    "pv_generation_kwh",
    "ev_kwh",
    "load_total_kwh",
    "load_non_ev_kwh",
}

_TYPICAL_REQUIRED = {
    "timestamp",
    "spot_price_kwh",
    "ev_kwh",
    "non_ev_kwh",
    "load_total_kwh",
}

_TYPICAL_RECOMMENDED = {"pv_generation_kwh"}


def _validate_columns(df: pd.DataFrame, required: set, name: str) -> None:
    missing = required - set(df.columns)
    if missing:
        raise ValueError(
            f"Dataset '{name}' is missing required columns: {sorted(missing)}. "
            f"Found: {sorted(df.columns.tolist())}"
        )


def _validate_timestamps(df: pd.DataFrame, name: str) -> None:
    """Check for NaTs, duplicates, and the expected 5-minute frequency."""
    ts = pd.to_datetime(df["timestamp"])

    n_nat = ts.isna().sum()
    if n_nat:
        raise ValueError(f"Dataset '{name}' has {n_nat} NaT timestamps.")

    n_dup = ts.duplicated().sum()
    if n_dup:
        raise ValueError(
            f"Dataset '{name}' has {n_dup} duplicate timestamps.  "
            "Run ensure_monotonic_unique() before saving."
        )

    # Check median interval is close to 5 minutes
    diffs = ts.sort_values().diff().dropna()
    median_min = diffs.median().total_seconds() / 60.0
    if not (4.5 <= median_min <= 5.5):
        warnings.warn(
            f"Dataset '{name}' has median interval of {median_min:.1f} min "
            f"(expected ~5 min).  Check for gaps or wrong resolution.",
            UserWarning,
            stacklevel=3,
        )


def _check_energy_consistency(df: pd.DataFrame, name: str) -> None:
    """Warn if derived load columns are physically inconsistent."""
    if "load_non_ev_kwh" in df.columns:
        neg = (df["load_non_ev_kwh"] < -0.01).sum()
        if neg:
            warnings.warn(
                f"Dataset '{name}': {neg} intervals with materially negative "
                "load_non_ev_kwh — check EV / Jemena alignment.",
                UserWarning,
                stacklevel=3,
            )

    if "pv_generation_kwh" in df.columns and "grid_export_kwh" in df.columns:
        pv_lt_exp = (
            df["pv_generation_kwh"] + 0.01 < df["grid_export_kwh"]
        ).sum()
        if pv_lt_exp:
            warnings.warn(
                f"Dataset '{name}': {pv_lt_exp} intervals where "
                "pv_generation_kwh < grid_export_kwh — possible time alignment issue.",
                UserWarning,
                stacklevel=3,
            )


# ---------------------------------------------------------------------------
# Public loaders
# ---------------------------------------------------------------------------

def load_interval_truth(path: Union[str, Path]) -> pd.DataFrame:
    """Load the interval ground-truth Parquet file.

    Expected columns:
        timestamp, grid_import_kwh, grid_export_kwh, pv_generation_kwh,
        ev_kwh, load_total_kwh, load_non_ev_kwh

    Returns a DataFrame sorted by timestamp with validated column types.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Interval truth file not found: {path}\n"
            "Run build_interval_truth.py to generate it."
        )

    df = pd.read_parquet(path)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.sort_values("timestamp").reset_index(drop=True)

    _validate_columns(df, _TRUTH_REQUIRED, path.name)
    _validate_timestamps(df, path.name)
    _check_energy_consistency(df, path.name)

    return df


def load_typical_year(path: Union[str, Path]) -> pd.DataFrame:
    """Load the typical-year Parquet file.

    Expected columns:
        timestamp, spot_price_kwh, ev_kwh, non_ev_kwh, load_total_kwh

    Recommended (warns if absent):
        pv_generation_kwh  — required for self-consumption scenarios

    Returns a DataFrame sorted by timestamp with validated column types.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Typical year file not found: {path}\n"
            "Run build_typical_year.py to generate it."
        )

    df = pd.read_parquet(path)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.sort_values("timestamp").reset_index(drop=True)

    _validate_columns(df, _TYPICAL_REQUIRED, path.name)
    _validate_timestamps(df, path.name)

    missing_recommended = _TYPICAL_RECOMMENDED - set(df.columns)
    if missing_recommended:
        warnings.warn(
            f"Typical year dataset is missing recommended columns: "
            f"{sorted(missing_recommended)}.  "
            "Self-consumption (PV buffer) scenarios will assume zero PV.  "
            "Re-run build_typical_year.py with pv_kwh included.",
            UserWarning,
            stacklevel=2,
        )

    # Derive load_non_ev_kwh if not present (typical year uses non_ev_kwh)
    if "load_non_ev_kwh" not in df.columns and "non_ev_kwh" in df.columns:
        df["load_non_ev_kwh"] = df["non_ev_kwh"]

    return df


def load_timeseries_csv(path: str) -> pd.DataFrame:
    """Load a half-hourly or 5-minute timeseries CSV (legacy support).

    Expected columns: timestamp, pv_kwh, load_kwh.
    """
    df = pd.read_csv(path, parse_dates=["timestamp"])
    df = df.set_index("timestamp").sort_index()
    return df


def load_prices(path: Union[str, Path]) -> pd.Series:
    """Load a 5-minute spot price Parquet file.

    Expected columns: timestamp, spot_price_kwh.
    Returns a pd.Series indexed by timestamp.
    """
    path = Path(path)
    df = pd.read_parquet(path)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.sort_values("timestamp").set_index("timestamp")

    if "spot_price_kwh" not in df.columns:
        raise ValueError(
            f"Price file '{path.name}' missing column 'spot_price_kwh'.  "
            "Run normalise_prices_to_5min.py to generate the correct file."
        )

    return df["spot_price_kwh"]


# ---------------------------------------------------------------------------
# Default path constants
# ---------------------------------------------------------------------------

DATA_DIR = Path("data")

INTERVAL_TRUTH_PATH  = DATA_DIR / "interval_truth_5min.parquet"
TYPICAL_YEAR_PATH    = DATA_DIR / "typical_year_5min.parquet"
PRICES_5MIN_PATH     = DATA_DIR / "prices_vic1_trading_5min_20200101_20251130.parquet"
