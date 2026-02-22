from __future__ import annotations

import re
import pandas as pd

from ..utils import parse_datetime_series, ensure_monotonic_unique, expand_30min_energy_to_5min

# ---------------------------------------------------------------------------
# Site constants
# ---------------------------------------------------------------------------

# Solar panels were installed on 30 December 2020.  Export data therefore
# starts on this date; the preceding period is import-only.  This constant
# is the authoritative reference used for validation and downstream
# pre/post-solar period splitting.
SOLAR_INSTALL_DATE = pd.Timestamp("2020-12-30")

# ---------------------------------------------------------------------------
# Format detection helpers
# ---------------------------------------------------------------------------

_TIME_COL_RE = re.compile(r"^\d{2}:\d{2}\s*-\s*\d{2}:\d{2}$")
_START_TIME_COL_RE = re.compile(r"^\d{1,2}:\d{2}$")


def _is_interval_col(col: str) -> bool:
    """Matches old Jemena format: 'HH:MM - HH:MM'."""
    return bool(_TIME_COL_RE.match(col.strip()))


def _is_start_time_col(col: str) -> bool:
    """Matches new Jemena format: 'H:MM' or 'HH:MM' (start-of-interval label)."""
    return bool(_START_TIME_COL_RE.match(col.strip()))


# ---------------------------------------------------------------------------
# New format: separate import / export files
# ---------------------------------------------------------------------------

def _load_jemena_split_file(csv_path: str) -> pd.DataFrame:
    """
    Internal loader for the new Jemena split-file format.

    Expected CSV structure:
      - Column 'Date'    : YYYYMMDD integer
      - 48 columns named as start-of-interval times: '0:00', '0:30', … '23:30'
      - Values           : kWh per 30-minute interval

    Returns a long-form DataFrame with columns:
      - timestamp (end-of-interval, tz-naive AEST)
      - kwh_30min
    """
    df = pd.read_csv(csv_path)
    df.columns = [c.strip() for c in df.columns]

    if "Date" not in df.columns:
        raise ValueError(f"Expected a 'Date' column in {csv_path!r}.")

    start_time_cols = [c for c in df.columns if _is_start_time_col(c)]
    if len(start_time_cols) != 48:
        raise ValueError(
            f"Expected 48 start-of-interval columns in {csv_path!r}, "
            f"found {len(start_time_cols)}."
        )

    # Parse YYYYMMDD integer → date
    # Parse dates robustly — handles YYYYMMDD integer and falls back to mixed
    # inference for any anomalous values (e.g. NMI injected mid-file by Jemena).
    raw_dates = df["Date"].astype(str).str.strip()
    parsed = pd.to_datetime(raw_dates, format="%Y%m%d", errors="coerce")
    if parsed.isna().any():
        import warnings
        fallback = pd.to_datetime(raw_dates, format="mixed", dayfirst=True, errors="coerce")
        n_recovered = int(fallback[parsed.isna()].notna().sum())
        if n_recovered:
            warnings.warn(
                f"{parsed.isna().sum()} date(s) in {csv_path!r} not in YYYYMMDD format "
                f"— recovered {n_recovered} via mixed parser.",
                UserWarning, stacklevel=3,
            )
        parsed = parsed.fillna(fallback)
    corrupt = int(parsed.isna().sum())
    if corrupt:
        bad = raw_dates[parsed.isna()].tolist()
        import warnings
        warnings.warn(
            f"{corrupt} corrupt/unparseable Date value(s) in {csv_path!r} — "
            f"dropping rows: {bad}",
            UserWarning, stacklevel=3,
        )
    df["Date"] = parsed
    df = df.dropna(subset=["Date"])

    # Melt to long form
    long = df.melt(
        id_vars=["Date"],
        value_vars=start_time_cols,
        var_name="start_time",
        value_name="kwh_30min",
    )
    long["kwh_30min"] = pd.to_numeric(long["kwh_30min"], errors="coerce").fillna(0.0)

    # Convert start-of-interval label → end-of-interval timestamp.
    # Each column name is the 30-min period START (e.g. '23:30' ends at 00:00 next day).
    start_dt = pd.to_datetime(
        long["Date"].dt.strftime("%Y-%m-%d") + " " + long["start_time"],
        format="%Y-%m-%d %H:%M",
        errors="coerce",
    )
    if start_dt.isna().any():
        raise ValueError(f"Failed to parse start-of-interval timestamps in {csv_path!r}.")

    end_dt = start_dt + pd.Timedelta(minutes=30)
    long["timestamp"] = end_dt
    long = long.drop(columns=["Date", "start_time"])

    return long[["timestamp", "kwh_30min"]]


def load_jemena_split(import_csv: str, export_csv: str) -> pd.DataFrame:
    """
    Loads the new-format Jemena data from separate import and export CSV files
    and returns a combined wide DataFrame (one row per 30-min interval).

    Output columns:
      - timestamp              (end-of-interval, tz-naive AEST)
      - grid_import_kwh_30min
      - grid_export_kwh_30min
    """
    imp = _load_jemena_split_file(import_csv).rename(columns={"kwh_30min": "grid_import_kwh_30min"})
    exp = _load_jemena_split_file(export_csv).rename(columns={"kwh_30min": "grid_export_kwh_30min"})

    merged = imp.merge(exp, on="timestamp", how="outer").fillna(0.0)

    # Jemena CSVs sometimes contain an NMI separator row (e.g. '6001052202') that
    # gets dropped during date parsing, but causes data on either side of the separator
    # to be treated as separate date-groups — resulting in duplicate timestamps where
    # one copy has real values and the other has zeros.  Summing collapses these safely.
    n_dups = merged["timestamp"].duplicated().sum()
    if n_dups:
        import warnings
        warnings.warn(
            f"load_jemena_split: {n_dups} duplicate timestamps found after merge "
            f"(likely caused by an NMI separator row in the source CSV). "
            f"Collapsing by summing — verify totals look correct.",
            UserWarning,
            stacklevel=2,
        )
        merged = merged.groupby("timestamp", as_index=False).sum()

    merged = ensure_monotonic_unique(merged, "timestamp")

    # Validate: no export energy should appear before solar installation.
    pre_solar_export = merged.loc[
        (merged["timestamp"].dt.normalize() < SOLAR_INSTALL_DATE)
        & (merged["grid_export_kwh_30min"] > 0),
        "grid_export_kwh_30min",
    ]
    if not pre_solar_export.empty:
        import warnings
        warnings.warn(
            f"{len(pre_solar_export)} interval(s) show non-zero grid export before the "
            f"solar installation date ({SOLAR_INSTALL_DATE.date()}).  "
            f"Maximum suspect value: {pre_solar_export.max():.4f} kWh.  "
            "Check the export CSV for data quality issues.",
            UserWarning,
            stacklevel=2,
        )

    return merged[["timestamp", "grid_import_kwh_30min", "grid_export_kwh_30min"]]


def load_jemena_split_to_5min(import_csv: str, export_csv: str) -> pd.DataFrame:
    """
    Loads new-format Jemena split files and expands to 5-minute resolution by
    distributing each 30-min kWh value evenly across its six 5-min sub-intervals.

    Output columns:
      - timestamp        (5-min, end-of-interval)
      - grid_import_kwh
      - grid_export_kwh
    """
    df30 = load_jemena_split(import_csv, export_csv)

    imp5 = expand_30min_energy_to_5min(df30, "timestamp", "grid_import_kwh_30min").rename(
        columns={"grid_import_kwh_30min": "grid_import_kwh"}
    )
    exp5 = expand_30min_energy_to_5min(df30, "timestamp", "grid_export_kwh_30min").rename(
        columns={"grid_export_kwh_30min": "grid_export_kwh"}
    )

    out = imp5.merge(exp5, on="timestamp", how="outer").fillna(0.0)
    out = ensure_monotonic_unique(out, "timestamp")
    return out[["timestamp", "grid_import_kwh", "grid_export_kwh"]]


# ---------------------------------------------------------------------------
# Legacy format: single combined file with CON/GEN column
# ---------------------------------------------------------------------------

def load_jemena_wide(csv_path: str, dayfirst: bool = True) -> pd.DataFrame:
    """
    Loads the original Jemena 'Residential' CSV (single file, wide format).
    One row per date, 48 half-hour columns, contains both Consumption and
    Generation rows distinguished by a 'CON/GEN' column.

    Returns the raw wide DataFrame.
    """
    df = pd.read_csv(csv_path)
    df.columns = [c.strip() for c in df.columns]
    return df


def jemena_to_30min_long(csv_path: str, dayfirst: bool = True) -> pd.DataFrame:
    """
    Converts the original Jemena wide CSV to a tidy long-form 30-minute
    DataFrame with end-of-interval timestamps.

    Output columns:
      - timestamp              (end-of-interval, 30-min)
      - grid_import_kwh_30min  (Consumption)
      - grid_export_kwh_30min  (Generation)
    """
    df = load_jemena_wide(csv_path, dayfirst=dayfirst)

    interval_cols = [c for c in df.columns if _is_interval_col(c)]
    if not interval_cols:
        raise ValueError(
            "No half-hour interval columns found in Jemena CSV "
            "(expected 'HH:MM - HH:MM' columns)."
        )

    if "CON/GEN" not in df.columns or "DATE" not in df.columns:
        raise ValueError("Jemena CSV missing required columns 'CON/GEN' and/or 'DATE'.")

    df["DATE"] = parse_datetime_series(df["DATE"], dayfirst=dayfirst)
    if df["DATE"].isna().any():
        bad = df[df["DATE"].isna()].head(20)
        raise ValueError(f"Unparseable DATE values in Jemena CSV (showing up to 20):\n{bad}")

    long = df.melt(
        id_vars=["CON/GEN", "DATE"],
        value_vars=interval_cols,
        var_name="interval",
        value_name="kwh_30min",
    )
    long["kwh_30min"] = pd.to_numeric(long["kwh_30min"], errors="coerce").fillna(0.0)

    end_time = long["interval"].str.split("-").str[1].str.strip()
    end_dt = pd.to_datetime(
        long["DATE"].dt.strftime("%Y-%m-%d") + " " + end_time, errors="coerce"
    )
    if end_dt.isna().any():
        bad = long[end_dt.isna()].head(20)
        raise ValueError(
            f"Failed to parse interval end timestamps (showing up to 20):\n{bad}"
        )

    midnight_mask = end_time.eq("00:00")
    end_dt[midnight_mask] = end_dt[midnight_mask] + pd.Timedelta(days=1)

    long["timestamp"] = end_dt
    long = long.drop(columns=["interval", "DATE"])

    pivot = long.pivot_table(
        index="timestamp",
        columns="CON/GEN",
        values="kwh_30min",
        aggfunc="sum",
    ).fillna(0.0).reset_index()

    col_map = {}
    for c in pivot.columns:
        if isinstance(c, str) and c.lower().startswith("consum"):
            col_map[c] = "grid_import_kwh_30min"
        if isinstance(c, str) and c.lower().startswith("gen"):
            col_map[c] = "grid_export_kwh_30min"
    pivot = pivot.rename(columns=col_map)

    if "grid_import_kwh_30min" not in pivot.columns:
        pivot["grid_import_kwh_30min"] = 0.0
    if "grid_export_kwh_30min" not in pivot.columns:
        pivot["grid_export_kwh_30min"] = 0.0

    pivot = ensure_monotonic_unique(pivot, "timestamp")
    return pivot[["timestamp", "grid_import_kwh_30min", "grid_export_kwh_30min"]]


def jemena_to_5min(csv_path: str, dayfirst: bool = True) -> pd.DataFrame:
    """
    Produces 5-minute import/export energy series from the original Jemena
    combined CSV by expanding each 30-min value evenly across its six
    5-min sub-intervals.

    Output columns:
      - timestamp        (5-min, end-of-interval)
      - grid_import_kwh
      - grid_export_kwh
    """
    df30 = jemena_to_30min_long(csv_path, dayfirst=dayfirst)

    imp5 = expand_30min_energy_to_5min(df30, "timestamp", "grid_import_kwh_30min").rename(
        columns={"grid_import_kwh_30min": "grid_import_kwh"}
    )
    exp5 = expand_30min_energy_to_5min(df30, "timestamp", "grid_export_kwh_30min").rename(
        columns={"grid_export_kwh_30min": "grid_export_kwh"}
    )

    out = imp5.merge(exp5, on="timestamp", how="outer").fillna(0.0)
    out = ensure_monotonic_unique(out, "timestamp")
    return out[["timestamp", "grid_import_kwh", "grid_export_kwh"]]


def load_jemena(*args, **kwargs):
    """
    Backwards-compatible alias for load_jemena_wide.
    For new-format data (separate import/export files), use load_jemena_split().
    """
    return load_jemena_wide(*args, **kwargs)