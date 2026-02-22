"""
build_typical_year_2021_2023.py
================================
Builds a 30-minute typical year of household load, solar generation, and
an EV weekly charge profile from 2021-2023 source data.

Slot averaging rules (per project spec):
  - Solar:         (month, hour, minute)         — no DOW; solar is weather/season driven
  - Household load:(month, day-of-week, hour, minute) — DOW sensitive

EV typical week:
  - Built from charger transaction history (May 2025 – Feb 2026)
  - Energy distributed to 30-min slots by session overlap
  - Averaged by (day-of-week, hour, minute)

Run from project root with venv active:
    python scripts\\build_typical_year_2021_2023.py

Override paths via environment variables:
    set JEMENA_IMPORT_CSV=data\\Jemena_import.csv
    set JEMENA_EXPORT_CSV=data\\Jemena_export.csv
    set SOLAR_CSV=data\\Solar_data.csv
    set EV_CSV=data\\EV_charger_transactions.csv
    python scripts\\build_typical_year_2021_2023.py
"""

from __future__ import annotations

import os
import re
import sys
import warnings
from datetime import date, timedelta

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

IMPORT_CSV  = os.environ.get("JEMENA_IMPORT_CSV",  r"data\Jemena_import.csv")
EXPORT_CSV  = os.environ.get("JEMENA_EXPORT_CSV",  r"data\Jemena_export.csv")
SOLAR_CSV   = os.environ.get("SOLAR_CSV",           r"data\Solar_data.csv")
EV_CSV      = os.environ.get("EV_CSV",              r"data\EV_charger_transactions.csv")

OUT_DIR     = os.environ.get("OUT_DIR", "data")

WINDOW_START = pd.Timestamp("2021-01-01")
WINDOW_END   = pd.Timestamp("2024-01-01")   # exclusive
CANONICAL_YEAR = 2023                        # non-leap; most recent in window

SOLAR_INSTALL_DATE = pd.Timestamp("2020-12-30")
DST_CHANGEOVER_HOUR = 4  # modelled inverter DST bug

# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------

def _ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def _first_sunday(year: int, month: int) -> date:
    d = date(year, month, 1)
    return d + timedelta(days=(6 - d.weekday()) % 7)


def _is_in_dst(ts: pd.Series) -> pd.Series:
    """Victorian DST with configurable changeover hour (models inverter bug)."""
    t = pd.to_datetime(ts)
    season_start_year = t.dt.year.where(t.dt.month >= 10, t.dt.year - 1)
    start_day = season_start_year.map(lambda y: _first_sunday(y, 10))
    end_day   = (season_start_year + 1).map(lambda y: _first_sunday(y, 4))
    d  = t.dt.date
    hr = t.dt.hour
    in_core  = (d > start_day) & (d < end_day)
    on_start = (d == start_day) & (hr >= DST_CHANGEOVER_HOUR)
    on_end   = (d == end_day)   & (hr <  DST_CHANGEOVER_HOUR)
    return in_core | on_start | on_end


def _to_aest(ts: pd.Series) -> pd.Series:
    """Convert DST-aware solar timestamps to AEST (subtract 1h during DST)."""
    return pd.to_datetime(ts) - pd.to_timedelta(_is_in_dst(ts).astype(int), unit="h")


_START_COL_RE = re.compile(r"^\d{1,2}:\d{2}$")


# ---------------------------------------------------------------------------
# 1. Load Jemena (new split-file format) → 30-min
# ---------------------------------------------------------------------------

def load_jemena_30min(import_csv: str, export_csv: str) -> pd.DataFrame:
    """Returns 30-min end-of-interval DataFrame: timestamp, grid_import_kwh, grid_export_kwh."""
    def _load(path, col):
        df = pd.read_csv(path)
        df.columns = [c.strip() for c in df.columns]
        st_cols = [c for c in df.columns if _START_COL_RE.match(c)]
        assert len(st_cols) == 48, f"Expected 48 interval cols in {path}, got {len(st_cols)}"
        # Parse dates robustly — handles YYYYMMDD integer, YYYY-MM-DD, D/MM/YYYY, etc.
        # Also drops corrupt rows (e.g. NMI/meter numbers injected mid-file by Jemena export).
        raw_dates = df["Date"].astype(str).str.strip()
        parsed = pd.to_datetime(raw_dates, format="%Y%m%d", errors="coerce")
        if parsed.isna().any():
            fallback = pd.to_datetime(raw_dates, format="mixed", dayfirst=True, errors="coerce")
            n_recovered = int(fallback[parsed.isna()].notna().sum())
            if n_recovered:
                print(f"  [jemena] {parsed.isna().sum()} date(s) in {os.path.basename(path)} "
                      f"not YYYYMMDD — recovered {n_recovered} via mixed parser.")
            parsed = parsed.fillna(fallback)
        corrupt = parsed.isna().sum()
        if corrupt:
            bad_vals = raw_dates[parsed.isna()].tolist()
            print(f"  [jemena] WARNING: {corrupt} corrupt Date value(s) in "
                  f"{os.path.basename(path)} — dropping rows: {bad_vals}")
        df["Date"] = parsed
        df = df.dropna(subset=["Date"])
        long = df.melt(id_vars=["Date"], value_vars=st_cols,
                       var_name="start_time", value_name="kwh")
        long["kwh"] = pd.to_numeric(long["kwh"], errors="coerce").fillna(0.0)
        start_dt = pd.to_datetime(
            long["Date"].dt.strftime("%Y-%m-%d") + " " + long["start_time"],
            format="%Y-%m-%d %H:%M", errors="coerce")
        long["timestamp"] = start_dt + pd.Timedelta(minutes=30)
        return long[["timestamp", "kwh"]].rename(columns={"kwh": col})

    imp = _load(import_csv, "grid_import_kwh")
    exp = _load(export_csv, "grid_export_kwh")
    df = imp.merge(exp, on="timestamp", how="outer").fillna(0.0)
    df = df.sort_values("timestamp").drop_duplicates("timestamp").reset_index(drop=True)
    return df


# ---------------------------------------------------------------------------
# 2. Load solar → aggregate to 30-min AEST
# ---------------------------------------------------------------------------

def load_solar_30min(solar_csv: str) -> pd.DataFrame:
    """
    Returns 30-min end-of-interval pv_generation_kwh aligned to AEST.

    Solar 'Time' is start-of-interval in local civil time (DST-aware).
    Steps:
      1. Parse timestamps
      2. Convert kW → kWh per 5-min interval
      3. DST-correct to AEST
      4. Bucket to 30-min end-of-interval (floor to 30min + 30min)
      5. Sum energy within each bucket
    """
    df = pd.read_csv(solar_csv)

    # Find AC power column
    power_col = next(
        (c for c in df.columns if "total active power" in c.lower()),
        None
    )
    if power_col is None:
        raise ValueError(f"No 'Total active power' column found in {solar_csv}. Columns: {list(df.columns)}")

    ts_raw = pd.to_datetime(df["Time"], dayfirst=True, errors="coerce", format="mixed")
    bad = ts_raw.isna().sum()
    if bad / len(df) > 0.02:
        raise ValueError(f"Solar timestamp parse failure too high: {bad}/{len(df)} rows unparseable.")
    if bad:
        print(f"  [solar] Dropping {bad} rows with unparseable timestamps.")

    df = df[ts_raw.notna()].copy()
    ts_raw = ts_raw[ts_raw.notna()].reset_index(drop=True)
    df = df.reset_index(drop=True)

    # 5-min energy from power
    power_kw = pd.to_numeric(df[power_col], errors="coerce").fillna(0.0)
    df["pv_kwh_5min"] = power_kw * (5.0 / 60.0)

    # DST → AEST
    df["ts_aest"] = _to_aest(ts_raw)

    # Bucket: start-of-interval → 30-min end-of-interval
    # floor('30min') maps 00:00–00:25 → 00:00; + 30min → 00:30 ✓
    df["bucket"] = df["ts_aest"].dt.floor("30min") + pd.Timedelta(minutes=30)

    agg = df.groupby("bucket", as_index=False)["pv_kwh_5min"].sum()
    agg = agg.rename(columns={"bucket": "timestamp", "pv_kwh_5min": "pv_generation_kwh"})
    return agg


# ---------------------------------------------------------------------------
# 3. Merge and derive household load
# ---------------------------------------------------------------------------

def build_interval_truth(import_csv, export_csv, solar_csv) -> pd.DataFrame:
    print("\n[1/4] Loading Jemena...")
    jem = load_jemena_30min(import_csv, export_csv)
    print(f"      Jemena: {len(jem):,} intervals, "
          f"{jem['timestamp'].min().date()} → {jem['timestamp'].max().date()}")

    print("[2/4] Loading solar...")
    sol = load_solar_30min(solar_csv)
    print(f"      Solar:  {len(sol):,} 30-min buckets, "
          f"{sol['timestamp'].min().date()} → {sol['timestamp'].max().date()}")

    print("[3/4] Merging and filtering 2021-2023...")
    df = jem.merge(sol, on="timestamp", how="left")
    df["pv_generation_kwh"] = df["pv_generation_kwh"].fillna(0.0)

    # Filter to window
    mask = (df["timestamp"] >= WINDOW_START) & (df["timestamp"] < WINDOW_END)
    df = df[mask].copy()

    # Validate: no export before solar install
    pre = df[(df["timestamp"].dt.normalize() < SOLAR_INSTALL_DATE) &
             (df["grid_export_kwh"] > 0)]
    if not pre.empty:
        warnings.warn(f"{len(pre)} intervals have export before solar install date. Check data.")

    # Physical consistency check
    pv_lt_export = (df["pv_generation_kwh"] + 1e-6 < df["grid_export_kwh"]).sum()
    if pv_lt_export:
        print(f"  WARNING: {pv_lt_export} intervals where pv < grid_export "
              "(alignment or dropout). These affect load reconstruction.")

    # Reconstruct household load: import + pv - export
    df["household_load_kwh"] = (
        df["grid_import_kwh"] + df["pv_generation_kwh"] - df["grid_export_kwh"]
    )
    neg_load = (df["household_load_kwh"] < -1e-6).sum()
    if neg_load:
        print(f"  WARNING: {neg_load} intervals with negative household load "
              "(solar dropout during export period). Clipping to 0.")
    df["household_load_kwh"] = df["household_load_kwh"].clip(lower=0.0)

    df = df.sort_values("timestamp").reset_index(drop=True)
    print(f"      Merged: {len(df):,} intervals over "
          f"{df['timestamp'].dt.normalize().nunique()} days")

    return df


# ---------------------------------------------------------------------------
# 4. Solar gap report
# ---------------------------------------------------------------------------

def solar_gap_report(df: pd.DataFrame) -> pd.DataFrame:
    """
    Reports days where solar data was absent (inverter dropout).
    A day is counted as a dropout if pv_generation_kwh == 0 for all daylight
    intervals (08:00–18:00 AEST), which distinguishes genuine zero-generation
    days (winter night) from dropout days.
    """
    import calendar as cal

    daylight = df[(df["timestamp"].dt.hour >= 8) & (df["timestamp"].dt.hour < 18)].copy()
    daylight["date"] = daylight["timestamp"].dt.normalize()
    daily_pv = daylight.groupby("date")["pv_generation_kwh"].sum()

    all_dates = pd.date_range(WINDOW_START, WINDOW_END - pd.Timedelta(days=1), freq="D")
    rows = []
    date_series = pd.Series(all_dates)
    periods = date_series.dt.to_period("M")
    for ym in periods.unique():
        month_start = ym.to_timestamp()
        expected = cal.monthrange(ym.year, ym.month)[1]
        dates_in_month = pd.date_range(month_start, periods=expected, freq="D")
        zero_days = [d for d in dates_in_month if d in daily_pv.index and daily_pv[d] == 0]
        missing_days = [d for d in dates_in_month if d not in daily_pv.index]
        dropout = len(zero_days) + len(missing_days)
        rows.append({
            "month": str(ym),
            "expected_days": expected,
            "days_with_solar_data": expected - dropout,
            "dropout_days": dropout,
            "dropout_pct": round(100 * dropout / expected, 1),
        })

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 5. Build typical year
# ---------------------------------------------------------------------------

def _slot_keys_solar(ts: pd.Series) -> pd.DataFrame:
    """Solar slot: month × time-of-day (no DOW — solar is weather driven)."""
    t = pd.to_datetime(ts)
    return pd.DataFrame({
        "month":  t.dt.month,
        "hour":   t.dt.hour,
        "minute": t.dt.minute,
    })


def _slot_keys_load(ts: pd.Series) -> pd.DataFrame:
    """Load slot: month × day-of-week × time-of-day."""
    t = pd.to_datetime(ts)
    return pd.DataFrame({
        "month":  t.dt.month,
        "dow":    t.dt.dayofweek,   # 0=Monday
        "hour":   t.dt.hour,
        "minute": t.dt.minute,
    })


def build_typical_year(df: pd.DataFrame) -> pd.DataFrame:
    """
    Slot-averages the interval truth table into a canonical 30-min typical year.

    Canonical year: 2023 (non-leap; most recent in averaging window).
    Generates 17,520 intervals (365 × 48).
    """
    # Canonical 30-min index for 2023: end-of-interval timestamps
    canonical = pd.date_range(
        start=f"{CANONICAL_YEAR}-01-01 00:30",
        end=f"{CANONICAL_YEAR+1}-01-01 00:00",
        freq="30min",
    )

    # --- Solar ---
    solar_keys = _slot_keys_solar(df["timestamp"])
    solar_df = pd.concat([df[["pv_generation_kwh"]], solar_keys], axis=1)
    solar_mean = solar_df.groupby(
        ["month", "hour", "minute"], as_index=False
    )["pv_generation_kwh"].mean()

    # --- Household load ---
    load_keys = _slot_keys_load(df["timestamp"])
    load_df = pd.concat([df[["household_load_kwh"]], load_keys], axis=1)
    load_mean = load_df.groupby(
        ["month", "dow", "hour", "minute"], as_index=False
    )["household_load_kwh"].mean()

    # --- Map to canonical index ---
    idx_df = pd.DataFrame({
        "timestamp": canonical,
        "month":  canonical.month,
        "dow":    canonical.dayofweek,
        "hour":   canonical.hour,
        "minute": canonical.minute,
    })

    # Solar merge (month × hour × minute)
    out = idx_df.merge(
        solar_mean, on=["month", "hour", "minute"], how="left"
    )

    # Load merge (month × dow × hour × minute)
    out = out.merge(
        load_mean, on=["month", "dow", "hour", "minute"], how="left"
    )

    # Fallback for load slots with no data (sparse DOW × month combos):
    # drop DOW and use month × hour × minute average
    missing_load = out["household_load_kwh"].isna().sum()
    if missing_load > 0:
        load_nodow = load_df.groupby(
            ["month", "hour", "minute"], as_index=False
        )["household_load_kwh"].mean()
        fallback = idx_df.merge(load_nodow, on=["month", "hour", "minute"], how="left")
        out["household_load_kwh"] = out["household_load_kwh"].fillna(
            fallback["household_load_kwh"]
        )
        print(f"  [typical year] {missing_load} load slots filled via DOW fallback.")

    # Any remaining gaps (no data at all for that month/time) → 0
    remaining = out[["pv_generation_kwh", "household_load_kwh"]].isna().sum()
    if remaining.sum() > 0:
        print(f"  [typical year] Remaining NaN after fallback (filled with 0): {remaining.to_dict()}")

    out["pv_generation_kwh"]  = out["pv_generation_kwh"].fillna(0.0)
    out["household_load_kwh"] = out["household_load_kwh"].fillna(0.0)

    # Enforce physical non-negativity
    out["pv_generation_kwh"]  = out["pv_generation_kwh"].clip(lower=0.0)
    out["household_load_kwh"] = out["household_load_kwh"].clip(lower=0.0)

    return out[["timestamp", "pv_generation_kwh", "household_load_kwh"]].sort_values("timestamp")


# ---------------------------------------------------------------------------
# 6. EV typical week
# ---------------------------------------------------------------------------

def build_ev_typical_week(ev_csv: str) -> pd.DataFrame:
    """
    Builds a 30-min typical-week EV charge profile from transaction history.

    Energy from each session is distributed across 30-min slots proportionally
    by overlap (same method as ev.py). Slots are then averaged across all weeks
    and grouped by (day-of-week, hour, minute).

    Output: 336 rows (7 × 48), columns: dow, hour, minute, ev_kwh_per_week_slot
    """
    raw = pd.read_csv(ev_csv)
    raw.columns = [c.strip() for c in raw.columns]

    # Parse and clean
    raw["start_ts"] = pd.to_datetime(raw["Start"], errors="coerce")
    raw["end_ts"]   = pd.to_datetime(raw["End"],   errors="coerce")
    raw["energy_kwh"] = pd.to_numeric(raw["TotalChargedkWh"], errors="coerce").fillna(0.0)

    tx = raw.dropna(subset=["start_ts", "end_ts"]).copy()
    tx = tx[(tx["end_ts"] > tx["start_ts"]) & (tx["energy_kwh"] > 0.0)].copy()
    tx = tx.reset_index(drop=True)

    print(f"\n[EV] {len(tx)} valid sessions "
          f"({tx['start_ts'].min().date()} → {tx['start_ts'].max().date()})")

    n_weeks = (tx["start_ts"].max() - tx["start_ts"].min()).days / 7
    print(f"     Span: {n_weeks:.1f} weeks | "
          f"Total kWh: {tx['energy_kwh'].sum():.1f} | "
          f"kWh/week: {tx['energy_kwh'].sum() / n_weeks:.1f}")

    # Build a 30-min slot accumulator indexed by (dow, hour, minute)
    # We'll use a full canonical week: arbitrary Monday 00:30 → Sunday 24:00
    week_start = pd.Timestamp("2024-01-01 00:00")   # Monday
    week_slots = pd.date_range(
        week_start + pd.Timedelta("30min"),
        week_start + pd.Timedelta(days=7),
        freq="30min",
    )
    step = pd.Timedelta("30min")

    # Accumulate: for each session, map to the equivalent position in a generic week
    # by using dow + time-of-day, ignoring calendar date
    slot_kwh = pd.Series(0.0, index=week_slots)

    for row in tx.itertuples(index=False):
        s = row.start_ts
        e = row.end_ts
        energy = float(row.energy_kwh)

        # Build canonical-week equivalent start/end
        # Map session start to its DOW + time, anchored to week_start
        s_canonical = week_start + pd.Timedelta(days=s.dayofweek) + \
                      pd.Timedelta(hours=s.hour, minutes=s.minute, seconds=s.second)
        duration = e - s
        e_canonical = s_canonical + duration

        # Generate 30-min interval ends that overlap this session
        first_end = s_canonical.floor("30min") + step
        last_end  = e_canonical.ceil("30min")
        interval_ends = pd.date_range(first_end, last_end, freq="30min")

        if len(interval_ends) == 0:
            continue

        # Overlap proportion → energy allocation
        overlaps = np.array([
            max(0, (min(t_end, e_canonical) - max(t_end - step, s_canonical)).total_seconds())
            for t_end in interval_ends
        ], dtype=float)

        total_overlap = overlaps.sum()
        if total_overlap <= 0:
            continue

        alloc = energy * overlaps / total_overlap

        # Accumulate — wrap slots that overflow past Sunday back to the start of the week
        for t_end, a in zip(interval_ends, alloc):
            # Modulo-wrap into the canonical week
            offset = (t_end - week_start) % pd.Timedelta(days=7)
            wrapped = week_start + offset
            if wrapped == week_start:
                wrapped = week_start + pd.Timedelta(days=7)
            if wrapped in slot_kwh.index:
                slot_kwh[wrapped] += a

    # Average over the number of weeks spanned
    slot_kwh_avg = slot_kwh / n_weeks

    # Build output with DOW labels
    out = pd.DataFrame({
        "timestamp": week_slots,
        "dow":    week_slots.dayofweek,
        "dow_name": week_slots.strftime("%A"),
        "hour":   week_slots.hour,
        "minute": week_slots.minute,
        "ev_kwh_per_week_slot": slot_kwh_avg.values,
    })

    weekly_total = out["ev_kwh_per_week_slot"].sum()
    print(f"     Typical week total: {weekly_total:.2f} kWh")
    print(f"     Peak slot: {out.loc[out['ev_kwh_per_week_slot'].idxmax(), 'timestamp'].strftime('%A %H:%M')} "
          f"({out['ev_kwh_per_week_slot'].max():.3f} kWh)")

    return out[["dow", "dow_name", "hour", "minute", "ev_kwh_per_week_slot"]]


# ---------------------------------------------------------------------------
# 7. Summary diagnostics
# ---------------------------------------------------------------------------

def print_summary(typical: pd.DataFrame, ev_week: pd.DataFrame) -> None:
    print("\n" + "="*60)
    print("  TYPICAL YEAR SUMMARY")
    print("="*60)
    annual_pv   = typical["pv_generation_kwh"].sum()
    annual_load = typical["household_load_kwh"].sum()
    print(f"  Annual PV generation  : {annual_pv:>9,.1f} kWh")
    print(f"  Annual household load : {annual_load:>9,.1f} kWh")
    print(f"  Intervals             : {len(typical):,}")
    print(f"  PV zero intervals     : {(typical['pv_generation_kwh'] == 0).sum():,}")

    print("\n  Monthly PV and load:")
    typical["month"] = pd.to_datetime(typical["timestamp"]).dt.month
    monthly = typical.groupby("month")[["pv_generation_kwh", "household_load_kwh"]].sum()
    months = ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"]
    print(f"  {'Month':<6} {'PV (kWh)':>10} {'Load (kWh)':>12}")
    for m, row in monthly.iterrows():
        print(f"  {months[m-1]:<6} {row['pv_generation_kwh']:>10.1f} {row['household_load_kwh']:>12.1f}")

    print(f"\n  EV typical week total : {ev_week['ev_kwh_per_week_slot'].sum():>9.2f} kWh")
    print(f"  EV annual equivalent  : {ev_week['ev_kwh_per_week_slot'].sum() * 52.18:>9.1f} kWh")
    print("="*60)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> int:
    print("Build typical year 2021-2023")
    print(f"  Import  : {IMPORT_CSV}")
    print(f"  Export  : {EXPORT_CSV}")
    print(f"  Solar   : {SOLAR_CSV}")
    print(f"  EV      : {EV_CSV}")
    print(f"  Out dir : {OUT_DIR}")
    print(f"  Window  : {WINDOW_START.date()} → {(WINDOW_END - pd.Timedelta(days=1)).date()}")
    print(f"  Canonical year: {CANONICAL_YEAR}")

    for path in [IMPORT_CSV, EXPORT_CSV, SOLAR_CSV, EV_CSV]:
        if not os.path.exists(path):
            print(f"\nERROR: Missing file: {path}")
            return 1

    _ensure_dir(OUT_DIR)

    # Step 1-3: build interval truth
    truth = build_interval_truth(IMPORT_CSV, EXPORT_CSV, SOLAR_CSV)

    # Step 4: solar gap report
    print("\n[3/4] Building solar gap report...")
    gaps = solar_gap_report(truth)
    gap_path = os.path.join(OUT_DIR, "solar_gap_report.csv")
    gaps.to_csv(gap_path, index=False)
    print(f"      Wrote: {gap_path}")
    worst = gaps.nlargest(3, "dropout_pct")[["month", "dropout_days", "dropout_pct"]]
    print(f"      Worst dropout months: {worst.to_string(index=False)}")

    # Step 5: typical year
    print("\n[4/4] Building typical year...")
    typical = build_typical_year(truth)
    typical_path = os.path.join(OUT_DIR, "typical_year_30min.csv")
    typical.to_csv(typical_path, index=False)
    print(f"      Wrote: {typical_path}  ({len(typical):,} rows)")

    # Step 6: EV typical week
    ev_week = build_ev_typical_week(EV_CSV)
    ev_path = os.path.join(OUT_DIR, "ev_typical_week_30min.csv")
    ev_week.to_csv(ev_path, index=False)
    print(f"      Wrote: {ev_path}  ({len(ev_week)} rows)")

    # Summary
    print_summary(typical, ev_week)

    return 0


if __name__ == "__main__":
    sys.exit(main())