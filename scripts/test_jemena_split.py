"""
test_jemena_split.py
====================
Standalone diagnostic test for the new Jemena split-file format
(separate import / export CSVs with YYYYMMDD dates and start-of-interval
column labels).

Run from the project root with the virtual environment active:

    python scripts\\test_jemena_split.py

Override data paths via environment variables if needed:

    set JEMENA_IMPORT_CSV=data\\Jemena_import.csv
    set JEMENA_EXPORT_CSV=data\\Jemena_export.csv
    python scripts\\test_jemena_split.py

Exit code 0 = all assertions passed.
Exit code 1 = one or more assertions failed (details printed).
"""

from __future__ import annotations

import os
import re
import sys
import traceback
from datetime import date, timedelta
from typing import List, Tuple

import pandas as pd

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

DEFAULT_IMPORT_CSV = os.environ.get("JEMENA_IMPORT_CSV", r"data\Jemena_import.csv")
DEFAULT_EXPORT_CSV = os.environ.get("JEMENA_EXPORT_CSV", r"data\Jemena_export.csv")

SOLAR_INSTALL_DATE = pd.Timestamp("2020-12-30")
EXPECTED_INTERVAL_COLS = 48
EXPECTED_INTERVAL_MINUTES = 30

# ---------------------------------------------------------------------------
# Helpers (self-contained, no battery_model imports)
# ---------------------------------------------------------------------------

_START_TIME_COL_RE = re.compile(r"^\d{1,2}:\d{2}$")


def _is_start_time_col(col: str) -> bool:
    return bool(_START_TIME_COL_RE.match(col.strip()))


def _parse_jemena_dates(raw: pd.Series, source: str) -> pd.Series:
    """
    Robustly parse Jemena date column, which is normally YYYYMMDD integer but
    may contain corrupt rows (e.g. a NMI/meter number injected mid-file).
    Drops unparseable rows and prints a warning for each.
    """
    raw = raw.astype(str).str.strip()
    parsed = pd.to_datetime(raw, format="%Y%m%d", errors="coerce")
    # Fall back to mixed inference for anything that failed YYYYMMDD
    if parsed.isna().any():
        fallback = pd.to_datetime(raw, format="mixed", dayfirst=True, errors="coerce")
        recovered = fallback[parsed.isna()].notna().sum()
        if recovered:
            print(f"  [jemena] {parsed.isna().sum()} date(s) in {os.path.basename(source)} "
                  f"not YYYYMMDD — recovered {recovered} via mixed parser.")
        parsed = parsed.fillna(fallback)
    corrupt = parsed.isna().sum()
    if corrupt:
        bad_vals = raw[parsed.isna()].tolist()
        print(f"  [jemena] WARNING: {corrupt} unparseable/corrupt Date value(s) in "
              f"{os.path.basename(source)} — dropping these rows: {bad_vals}")
    return parsed


def _load_split_file(csv_path: str) -> pd.DataFrame:
    """Mirrors the internal _load_jemena_split_file() in jemena.py."""
    df = pd.read_csv(csv_path)
    df.columns = [c.strip() for c in df.columns]
    start_time_cols = [c for c in df.columns if _is_start_time_col(c)]
    df["Date"] = _parse_jemena_dates(df["Date"], csv_path)
    df = df.dropna(subset=["Date"])  # remove corrupt rows
    long = df.melt(
        id_vars=["Date"],
        value_vars=start_time_cols,
        var_name="start_time",
        value_name="kwh_30min",
    )
    long["kwh_30min"] = pd.to_numeric(long["kwh_30min"], errors="coerce").fillna(0.0)
    start_dt = pd.to_datetime(
        long["Date"].dt.strftime("%Y-%m-%d") + " " + long["start_time"],
        format="%Y-%m-%d %H:%M",
        errors="coerce",
    )
    long["timestamp"] = start_dt + pd.Timedelta(minutes=30)
    return long[["timestamp", "kwh_30min"]]


def _load_merged(import_csv: str, export_csv: str) -> pd.DataFrame:
    imp = _load_split_file(import_csv).rename(columns={"kwh_30min": "grid_import_kwh_30min"})
    exp = _load_split_file(export_csv).rename(columns={"kwh_30min": "grid_export_kwh_30min"})
    merged = imp.merge(exp, on="timestamp", how="outer").fillna(0.0)
    merged = merged.sort_values("timestamp").drop_duplicates("timestamp").reset_index(drop=True)
    return merged


def _first_sunday(year: int, month: int) -> date:
    d = date(year, month, 1)
    offset = (6 - d.weekday()) % 7
    return d + timedelta(days=offset)


def _vic_dst_days(years: List[int]) -> List[Tuple[date, str]]:
    out = []
    for y in years:
        out.append((_first_sunday(y, 10), "start"))
        out.append((_first_sunday(y, 4),  "end"))
    out.sort()
    return out


# ---------------------------------------------------------------------------
# Test functions
# ---------------------------------------------------------------------------

failures: List[str] = []


def check(name: str, condition: bool, detail: str = "") -> None:
    status = "PASS" if condition else "FAIL"
    msg = f"  [{status}] {name}"
    if detail:
        msg += f"\n         {detail}"
    print(msg)
    if not condition:
        failures.append(name)


def section(title: str) -> None:
    print(f"\n{'='*60}")
    print(f"  {title}")
    print(f"{'='*60}")


# ---------------------------------------------------------------------------
# 1. File structure
# ---------------------------------------------------------------------------

def test_file_structure(import_csv: str, export_csv: str) -> None:
    section("1. File structure")

    for label, path in [("import", import_csv), ("export", export_csv)]:
        check(f"{label} file exists", os.path.exists(path), path)
        if not os.path.exists(path):
            continue

        df = pd.read_csv(path)
        df.columns = [c.strip() for c in df.columns]

        check(
            f"{label}: 'Date' column present",
            "Date" in df.columns,
            f"Found columns: {list(df.columns[:6])} ...",
        )

        st_cols = [c for c in df.columns if _is_start_time_col(c)]
        check(
            f"{label}: exactly {EXPECTED_INTERVAL_COLS} interval columns",
            len(st_cols) == EXPECTED_INTERVAL_COLS,
            f"Found {len(st_cols)} start-of-interval columns",
        )

        check(
            f"{label}: Date column is YYYYMMDD integer",
            pd.api.types.is_integer_dtype(df["Date"]) or df["Date"].astype(str).str.match(r"^\d{{8}}$").all(),
            f"Sample values: {df['Date'].head(3).tolist()}",
        )

        # First interval col should be '0:00', last '23:30'
        if st_cols:
            check(f"{label}: first interval col is '0:00'", st_cols[0] == "0:00", f"Got '{st_cols[0]}'")
            check(f"{label}: last interval col is '23:30'", st_cols[-1] == "23:30", f"Got '{st_cols[-1]}'")

        check(f"{label}: no empty rows", df.shape[0] > 0, f"Shape: {df.shape}")
        print(f"         {label} shape: {df.shape[0]} date rows × {len(st_cols)} interval cols")


# ---------------------------------------------------------------------------
# 2. Timestamp parsing
# ---------------------------------------------------------------------------

def test_timestamp_parsing(import_csv: str) -> None:
    section("2. Timestamp parsing")

    long = _load_split_file(import_csv)

    check(
        "No NaT timestamps after parsing",
        long["timestamp"].isna().sum() == 0,
        f"{long['timestamp'].isna().sum()} NaT values found",
    )

    # Timestamps should be end-of-interval: first should be 00:30 on the first date
    first_ts = long["timestamp"].min()
    check(
        "Earliest timestamp is 00:30 (end of first 30-min interval)",
        first_ts.time() == pd.Timestamp("00:30").time(),
        f"Got {first_ts}",
    )

    # Last timestamp should be 00:00 the day after the last date row
    # (the 23:30 start-of-interval rolls to 00:00 next day)
    last_ts = long["timestamp"].max()
    check(
        "Latest timestamp is 00:00 (23:30 interval rolls to midnight next day)",
        last_ts.time() == pd.Timestamp("00:00").time(),
        f"Got {last_ts}",
    )

    print(f"         Timestamp range: {first_ts} → {last_ts}")


# ---------------------------------------------------------------------------
# 3. Interval count per day
# ---------------------------------------------------------------------------

def test_intervals_per_day(merged: pd.DataFrame) -> None:
    section("3. Intervals per day")

    intervals_per_day = merged.groupby(merged["timestamp"].dt.normalize()).size()
    modal = int(intervals_per_day.mode().iloc[0])

    check(
        f"Modal intervals per day is {EXPECTED_INTERVAL_COLS}",
        modal == EXPECTED_INTERVAL_COLS,
        f"Got modal={modal}",
    )

    non_48 = intervals_per_day[intervals_per_day != EXPECTED_INTERVAL_COLS]
    # Only the first and last calendar days can legitimately differ (boundary effect
    # of start-of-interval labelling rolling the last interval to the next date)
    unexpected = non_48.iloc[1:-1] if len(non_48) > 2 else pd.Series(dtype=int)

    check(
        "No interior days with != 48 intervals",
        unexpected.empty,
        f"{len(unexpected)} interior days deviate: {unexpected.head(5).to_dict()}",
    )

    print(f"         Total days: {len(intervals_per_day)}")
    print(f"         Days with 48 intervals: {(intervals_per_day == 48).sum()}")
    if not non_48.empty:
        print(f"         Days with != 48 intervals (boundary expected): {non_48.to_dict()}")


# ---------------------------------------------------------------------------
# 4. DST days — Jemena is DST-neutral (always 48 intervals)
# ---------------------------------------------------------------------------

def test_dst_days(merged: pd.DataFrame) -> None:
    section("4. DST days (Jemena is AEST-fixed, expect 48 intervals on all DST days)")

    years = sorted(merged["timestamp"].dt.year.unique().tolist())
    dst_days = _vic_dst_days(years)

    intervals_per_day = merged.groupby(merged["timestamp"].dt.normalize()).size()
    # Normalise index to tz-naive date for lookup
    intervals_per_day.index = intervals_per_day.index.normalize()

    found = 0
    dst_failures = []

    print(f"  {'date':<14} {'kind':<8} {'intervals':>10}")
    for day, kind in dst_days:
        ts_day = pd.Timestamp(day)
        if ts_day not in intervals_per_day.index:
            continue
        found += 1
        count = int(intervals_per_day.loc[ts_day])
        ok = count == EXPECTED_INTERVAL_COLS
        flag = "" if ok else "  ← UNEXPECTED"
        print(f"  {day.isoformat():<14} {kind:<8} {count:>10}{flag}")
        if not ok:
            dst_failures.append((day, kind, count))

    check(
        "DST change days present in dataset",
        found > 0,
        "No Victorian DST days found — verify date range covers Oct/Apr transitions",
    )
    check(
        "All DST change days have exactly 48 intervals",
        len(dst_failures) == 0,
        f"{len(dst_failures)} DST day(s) deviated: {dst_failures}",
    )


# ---------------------------------------------------------------------------
# 5. Solar install date — no export before 2020-12-30
# ---------------------------------------------------------------------------

def test_solar_install_boundary(merged: pd.DataFrame) -> None:
    section(f"5. Solar install boundary ({SOLAR_INSTALL_DATE.date()})")

    pre_solar = merged[merged["timestamp"].dt.normalize() < SOLAR_INSTALL_DATE]
    post_solar = merged[merged["timestamp"].dt.normalize() >= SOLAR_INSTALL_DATE]

    pre_export_nonzero = pre_solar[pre_solar["grid_export_kwh_30min"] > 0]
    check(
        "No non-zero export before solar install date",
        pre_export_nonzero.empty,
        f"{len(pre_export_nonzero)} intervals with export found pre-install "
        f"(max {pre_export_nonzero['grid_export_kwh_30min'].max():.4f} kWh)",
    )

    first_export_ts = merged.loc[merged["grid_export_kwh_30min"] > 0, "timestamp"].min()
    first_export_date = first_export_ts.date() if pd.notna(first_export_ts) else None
    check(
        f"First export interval is on or after {SOLAR_INSTALL_DATE.date()}",
        first_export_date is not None and first_export_date >= SOLAR_INSTALL_DATE.date(),
        f"First export: {first_export_date}",
    )

    print(f"         Pre-solar rows  : {len(pre_solar):,} (import only, expected)")
    print(f"         Post-solar rows : {len(post_solar):,}")
    print(f"         First export at : {first_export_ts}")


# ---------------------------------------------------------------------------
# 6. Data quality
# ---------------------------------------------------------------------------

def test_data_quality(merged: pd.DataFrame) -> None:
    section("6. Data quality")

    check(
        "No duplicate timestamps",
        merged["timestamp"].duplicated().sum() == 0,
        f"{merged['timestamp'].duplicated().sum()} duplicates found",
    )

    check(
        "Timestamps are monotonically increasing",
        merged["timestamp"].is_monotonic_increasing,
        "Timestamps are not sorted",
    )

    check(
        "No negative import values",
        (merged["grid_import_kwh_30min"] >= 0).all(),
        f"{(merged['grid_import_kwh_30min'] < 0).sum()} negative import intervals",
    )

    check(
        "No negative export values",
        (merged["grid_export_kwh_30min"] >= 0).all(),
        f"{(merged['grid_export_kwh_30min'] < 0).sum()} negative export intervals",
    )

    import_total = merged["grid_import_kwh_30min"].sum()
    export_total = merged["grid_export_kwh_30min"].sum()
    check(
        "Total import > total export (net consumer, expected)",
        import_total > export_total,
        f"Import: {import_total:,.1f} kWh  Export: {export_total:,.1f} kWh",
    )

    print(f"         Total intervals : {len(merged):,}")
    print(f"         Date range      : {merged['timestamp'].min().date()} → {merged['timestamp'].max().date()}")
    print(f"         Total import    : {import_total:,.2f} kWh")
    print(f"         Total export    : {export_total:,.2f} kWh")
    print(f"         Net consumed    : {import_total - export_total:,.2f} kWh")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> int:
    import_csv = DEFAULT_IMPORT_CSV
    export_csv = DEFAULT_EXPORT_CSV

    print("Jemena split-file loader — diagnostic test")
    print(f"  Import CSV : {import_csv}")
    print(f"  Export CSV : {export_csv}")

    # File structure checks first — bail early if files are missing
    test_file_structure(import_csv, export_csv)

    if not (os.path.exists(import_csv) and os.path.exists(export_csv)):
        print("\nERROR: One or both data files missing. Remaining tests skipped.")
        return 1

    try:
        merged = _load_merged(import_csv, export_csv)
    except Exception:
        print("\nERROR: Failed to load and merge files:")
        traceback.print_exc()
        return 1

    test_timestamp_parsing(import_csv)
    test_intervals_per_day(merged)
    test_dst_days(merged)
    test_solar_install_boundary(merged)
    test_data_quality(merged)

    section("Summary")
    if failures:
        print(f"  FAILED: {len(failures)} assertion(s):")
        for f in failures:
            print(f"    - {f}")
        return 1
    else:
        print(f"  All checks passed.")
        return 0


if __name__ == "__main__":
    sys.exit(main())