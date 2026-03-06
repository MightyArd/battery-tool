"""
build_data_pipeline.py
======================
Builds the two canonical datasets used by the battery simulation model:

  1. interval_truth_5min.parquet  — per-interval actuals, full date range
  2. typical_year_5min.parquet    — slot-averaged synthetic year for forward simulation

REPLACES (archived):
  - build_typical_year_2021_2023.py
  - scripts_build_typical_year.py
  - scripts_build_interval_truth.py

Load calculation method — Solar-weighted 5-min distribution:
  Load (N) = (Grid Import − Grid Export) + Solar

  The Jemena 30-min kWh readings for import and export are distributed across
  the six constituent 5-min intervals using the solar profile as a shaping signal:

    Export (H): proportional to solar kW
        → more export is allocated to the brightest 5-min sub-intervals

    Import (G): inversely proportional to solar kW
        → more import is allocated to the dimmest 5-min sub-intervals
           (when solar is covering load, less grid import is needed)

    Fallback (IFERROR): when solar = 0 for all 6 sub-intervals
        → equal allocation across all 6 sub-intervals

  Load at each 5-min interval:
    N = (G − H) + J
    where J = solar inverter kW reading for that 5-min interval

  Time alignment:
    Solar timestamps are in local civil time (AEDT during summer, AEST in winter)
    — no conversion applied; solar is used as-is.
    Jemena timestamps are shifted +60 min during DST periods (AEDT) only,
    bringing them into the same local-time reference frame as the solar data.
    In winter (AEST) no shift is applied.

  DST transition boundaries:
    At the DST end day (first Sunday April), two Jemena intervals can collide
    after the conditional shift. Collisions are resolved by summing kWh values.

Usage:
    python build_data_pipeline.py

Override paths via environment variables or edit DEFAULTS below:
    set JEMENA_IMPORT_CSV=C:\\dev\\battery-tool\\data\\Jemena_import.csv
    set JEMENA_EXPORT_CSV=C:\\dev\\battery-tool\\data\\Jemena_export.csv
    set SOLAR_CSV=C:\\dev\\battery-tool\\data\\Solar_data.csv
    set EV_CSV=C:\\dev\\battery-tool\\data\\EV_charger_transactions.csv
    set OUT_DIR=C:\\dev\\battery-tool\\data
    python build_data_pipeline.py

Configuration constants (edit as needed):
    JEMENA_TIMESHIFT_MIN  : DST correction for Jemena in minutes (default +60)
    WINDOW_START / END    : Date range for interval_truth and typical year averaging
    CANONICAL_YEAR        : Year used as the timestamp spine for typical_year output
    DST_CHANGEOVER_HOUR   : Inverter DST changeover hour assumption (default 4)
"""

from __future__ import annotations

import os
import re
import sys
import warnings
from datetime import date, timedelta

import numpy as np
import pandas as pd

# ─── DEFAULTS (override via environment variables) ────────────────────────────

DEFAULTS = {
    "JEMENA_IMPORT_CSV": r"C:\dev\battery-tool\data\Jemena_import.csv",
    "JEMENA_EXPORT_CSV": r"C:\dev\battery-tool\data\Jemena_export.csv",
    "SOLAR_CSV":         r"C:\dev\battery-tool\data\Solar_data.csv",
    "EV_CSV":            r"C:\dev\battery-tool\data\EV_charger_transactions.csv",
    "OUT_DIR":           r"C:\dev\battery-tool\data",
}

def _cfg(key: str) -> str:
    return os.environ.get(key, DEFAULTS[key])

# ─── PIPELINE CONSTANTS ───────────────────────────────────────────────────────

JEMENA_TIMESHIFT_MIN  = 60          # minutes — established via cross-correlation + grid search
DST_CHANGEOVER_HOUR   = 4           # inverter applies DST at 04:00, not 02:00
SOLAR_INSTALL_DATE    = pd.Timestamp("2020-12-30")

WINDOW_START          = pd.Timestamp("2021-01-01")
WINDOW_END            = pd.Timestamp("2025-01-01")  # exclusive; extend as new data arrives

CANONICAL_YEAR        = 2023        # non-leap; most recent full year in averaging window

# Slot-averaging lookback windows for typical year
LOAD_AVERAGE_YEARS    = 3           # household non-EV load: average over this many years
SOLAR_AVERAGE_YEARS   = 3           # solar generation: average over this many years
EV_AVERAGE_MONTHS     = 12          # EV load: average over this many months (EV only recent)

# Expected baseload range for validation
BASELOAD_MIN_KW       = 0.200
BASELOAD_MAX_KW       = 0.600

# Known validation periods (used in diagnostics only, not in pipeline logic)
AWAY_PERIOD_START     = "2021-01-02"
AWAY_PERIOD_END       = "2021-01-09"


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 1 — UTILITIES
# ═══════════════════════════════════════════════════════════════════════════════

def _ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def _first_sunday(year: int, month: int) -> date:
    d = date(year, month, 1)
    return d + timedelta(days=(6 - d.weekday()) % 7)


def _is_in_dst(ts: pd.Series) -> pd.Series:
    """
    Victorian DST flag with configurable changeover hour.
    The solar inverter applies its DST transition at DST_CHANGEOVER_HOUR (04:00)
    rather than the official 02:00. This must be accounted for when converting
    inverter timestamps to AEST.
    """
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



_JEMENA_TIME_COL_RE = re.compile(r"^\d{1,2}:\d{2}$")


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 2 — DATA LOADING
# ═══════════════════════════════════════════════════════════════════════════════

def load_jemena_raw(import_csv: str, export_csv: str) -> pd.DataFrame:
    """
    Load Jemena split-file CSVs into a long-form DataFrame.

    Returns columns:
        interval_start  (tz-naive, local clock, NO timeshift applied)
        import_kwh      (grid consumption per 30-min window)
        export_kwh      (solar export per 30-min window)

    NOTE: interval_start is the START of the Jemena measurement window
    as labelled in the CSV column headers. The +60 min correction is applied
    later (in build_interval_truth_5min) so that the raw data remains reusable
    and the correction is explicit and auditable.
    """
    def _load_file(path: str, col: str) -> pd.DataFrame:
        df = pd.read_csv(path, dtype=str)
        df.columns = [c.strip() for c in df.columns]
        time_cols = [c for c in df.columns if _JEMENA_TIME_COL_RE.match(c)]
        if len(time_cols) != 48:
            raise ValueError(
                f"Expected 48 interval columns in {path}, found {len(time_cols)}. "
                f"Check file format."
            )

        # Robust date parsing: primary YYYYMMDD, fallback to mixed
        raw_dates = df["Date"].astype(str).str.strip()
        parsed    = pd.to_datetime(raw_dates, format="%Y%m%d", errors="coerce")
        if parsed.isna().any():
            fallback = pd.to_datetime(raw_dates, format="mixed", dayfirst=True, errors="coerce")
            recovered = int(fallback[parsed.isna()].notna().sum())
            if recovered:
                print(f"  [jemena] {parsed.isna().sum()} non-YYYYMMDD date(s) in "
                      f"{os.path.basename(path)} — recovered {recovered} via mixed parser.")
            parsed = parsed.fillna(fallback)

        corrupt = int(parsed.isna().sum())
        if corrupt:
            bad = raw_dates[parsed.isna()].tolist()
            print(f"  [jemena] WARNING: dropping {corrupt} corrupt row(s) in "
                  f"{os.path.basename(path)}: {bad}")
        df["Date"] = parsed
        df = df.dropna(subset=["Date"])

        long = df.melt(id_vars=["Date"], value_vars=time_cols,
                       var_name="col_label", value_name="kwh")
        long["kwh"] = pd.to_numeric(long["kwh"], errors="coerce").fillna(0.0)

        # Column labels are interval START times
        interval_start = pd.to_datetime(
            long["Date"].dt.strftime("%Y-%m-%d") + " " + long["col_label"],
            format="%Y-%m-%d %H:%M", errors="coerce"
        )
        long["interval_start"] = interval_start
        long = long.dropna(subset=["interval_start"])
        return (long[["interval_start", "kwh"]]
                .rename(columns={"kwh": col})
                .sort_values("interval_start")
                .reset_index(drop=True))

    imp = _load_file(import_csv, "import_kwh")
    exp = _load_file(export_csv, "export_kwh")
    df  = (imp.merge(exp, on="interval_start", how="outer")
              .fillna(0.0)
              .sort_values("interval_start")
              .drop_duplicates("interval_start")
              .reset_index(drop=True))
    return df


def load_solar_5min_local(solar_csv: str) -> pd.DataFrame:
    """
    Load solar inverter CSV and return a 5-min series in local civil time.

    Solar timestamps are recorded by the inverter in local civil time
    (AEDT during summer, AEST in winter). They are used as-is — no DST
    conversion is applied. The Jemena DST shift brings Jemena into the
    same local-time reference frame, so no solar adjustment is needed.

    Returns columns:
        timestamp   (local civil time, tz-naive, start-of-interval)
        solar_kw    (AC output, kW)
    """
    df = pd.read_csv(solar_csv)
    power_col = next(
        (c for c in df.columns if "total active power" in c.lower()), None
    )
    if power_col is None:
        raise ValueError(
            f"No 'Total active power' column in {solar_csv}. "
            f"Columns: {list(df.columns)}"
        )

    ts_raw = pd.to_datetime(df["Time"], format="mixed", dayfirst=True, errors="coerce")
    bad = ts_raw.isna().sum()
    if bad / max(len(df), 1) > 0.02:
        raise ValueError(f"Solar timestamp parse failure rate too high: {bad}/{len(df)}")
    if bad:
        print(f"  [solar] Dropping {bad} rows with unparseable timestamps.")

    df      = df[ts_raw.notna()].copy().reset_index(drop=True)
    ts      = ts_raw[ts_raw.notna()].reset_index(drop=True)
    solar_kw = pd.to_numeric(df[power_col], errors="coerce").fillna(0.0)

    result = pd.DataFrame({
        "timestamp": pd.to_datetime(ts),   # local time, no conversion
        "solar_kw":  solar_kw,
    })
    result = (result.sort_values("timestamp")
                    .drop_duplicates("timestamp")
                    .reset_index(drop=True))
    return result


def load_ev_transactions(ev_csv: str) -> pd.DataFrame:
    """
    Load EV charger transaction CSV.

    Returns columns: start_ts, end_ts, energy_kwh
    """
    df = pd.read_csv(ev_csv)
    df.columns = [c.strip() for c in df.columns]
    for col in ["Start", "End", "TotalChargedkWh"]:
        if col not in df.columns:
            raise ValueError(f"EV CSV missing required column '{col}'. Found: {list(df.columns)}")

    df["start_ts"]   = pd.to_datetime(df["Start"], errors="coerce")
    df["end_ts"]     = pd.to_datetime(df["End"],   errors="coerce")
    df["energy_kwh"] = pd.to_numeric(df["TotalChargedkWh"], errors="coerce").fillna(0.0)

    df = df.dropna(subset=["start_ts", "end_ts"])
    df = df[(df["end_ts"] > df["start_ts"]) & (df["energy_kwh"] > 0.0)].copy()
    return df[["start_ts", "end_ts", "energy_kwh"]].reset_index(drop=True)


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 3 — SOLAR-WEIGHTED LOAD CALCULATION
# ═══════════════════════════════════════════════════════════════════════════════

# Epsilon for inverse-weighting denominator: 0.001 kW = 1 W
_WEIGHT_EPS = 0.001


def _apply_jemena_timeshift(jem: pd.DataFrame, shift_minutes: int) -> pd.DataFrame:
    """
    Apply a DST-conditional timeshift to Jemena interval_start timestamps.

    Jemena records timestamps in AEST (UTC+10) year-round. The solar inverter
    records in local civil time (AEDT UTC+11 in summer, AEST UTC+10 in winter).
    To merge on the same timeline, Jemena is shifted forward by 60 min during
    DST periods — bringing it into local civil time to match solar.
    In winter (AEST) both sources are already aligned; no shift is applied.

    At the DST end boundary (first Sunday April), two Jemena intervals can
    collide after the conditional shift. Collisions are resolved downstream
    by summing the kWh values of the colliding windows.

    VALIDATION REQUIRED:
      This shift was established empirically on summer (AEDT) data only.
      Inspect a clear winter day in the output parquet to confirm the
      zero-shift assumption for winter is correct. If winter load shows
      solar-correlation artefacts, extend the shift to apply year-round.
    """
    shifted  = jem.copy()
    is_dst   = _is_in_dst(shifted["interval_start"])
    shift_td = pd.to_timedelta(is_dst.astype(int) * shift_minutes, unit="min")
    shifted["interval_start"] = shifted["interval_start"] + shift_td

    n_shifted   = int(is_dst.sum())
    n_unshifted = int((~is_dst).sum())
    print(f"  [timeshift] DST-conditional +{shift_minutes} min applied:")
    print(f"              {n_shifted:,} intervals shifted   (DST / summer, AEDT)")
    print(f"              {n_unshifted:,} intervals unshifted (AEST / winter)")
    print(f"              *** Manual validation of winter profile required ***")
    return shifted


def build_load_5min_solar_weighted(
    jem_raw:    pd.DataFrame,
    solar_5min: pd.DataFrame,
    grid_5min:  pd.DatetimeIndex,
    shift_minutes: int = JEMENA_TIMESHIFT_MIN,
) -> pd.DataFrame:
    """
    Calculate 5-min household load using solar-weighted Jemena distribution.

    Formula per 5-min interval i within Jemena 30-min window w:
        G_i = import_kwh_w × w_import_i × 12    (kW)
        H_i = export_kwh_w × w_export_i × 12    (kW)
        N_i = (G_i − H_i) + J_i

    Weight derivation for window w with solar values J[0..5]:

        Export weights — proportional to solar (export when sun is strongest):
            w_export[i] = J[i] / sum(J)
            Fallback when sum(J) = 0: equal split 1/n

        Import weights — inverse to solar (import when sun is weakest):
            w_import[i] = (max(J) − J[i] + ε) / sum(max(J) − J + ε)
            Fallback when sum = 0: equal split 1/n

        Using (max−J+ε) gives smooth, bounded weights without extreme values.
        ε = 0.001 kW ensures non-zero weights even when all J are identical.

    Energy is conserved by construction:
        sum_i(G_i × 5/60) = import_kwh_w   (weights sum to 1)
        sum_i(H_i × 5/60) = export_kwh_w

    Returns a DataFrame indexed on grid_5min with columns:
        load_kw, load_kwh, grid_import_kwh, grid_export_kwh
    """
    # ── Step 1: DST-conditional Jemena timeshift ─────────────────────────────
    jem = _apply_jemena_timeshift(jem_raw, shift_minutes)
    jem = jem.set_index("interval_start")

    n_dupes = int(jem.index.duplicated().sum())
    if n_dupes:
        print(f"  [timeshift] {n_dupes} duplicate timestamp(s) after DST shift "
              f"— resolving by summing kWh (expected at DST boundaries).")
        jem = jem.groupby(level=0)[["import_kwh", "export_kwh"]].sum()

    # ── Step 2: build solar series on the 5-min grid (local time, no conversion)
    solar_idx = solar_5min.set_index("timestamp")["solar_kw"]
    solar_kw  = solar_idx.reindex(grid_5min).ffill(limit=3).fillna(0.0)

    # ── Step 3: map each 5-min slot to its parent Jemena 30-min window ───────
    # Both sources are now in local civil time; floor("30min") is the join key.
    solar_df = pd.DataFrame({
        "timestamp":  grid_5min,
        "solar_kw":   solar_kw.values,
        "jem_window": pd.DatetimeIndex(grid_5min).floor("30min"),
    })

    # ── Step 4: compute per-window weights ────────────────────────────────────
    def _apply_weights(grp: pd.DataFrame) -> pd.DataFrame:
        J   = grp["solar_kw"].values.astype(float)
        n   = len(J)

        # Export: proportional to solar
        w_exp   = J.copy()
        s_exp   = w_exp.sum()
        if s_exp <= 0:
            w_exp = np.ones(n)
            s_exp = float(n)
        w_exp = w_exp / s_exp

        # Import: inversely proportional (high import when low solar)
        w_imp   = (J.max() - J) + _WEIGHT_EPS
        s_imp   = w_imp.sum()
        if s_imp <= 0:
            w_imp = np.ones(n)
            s_imp = float(n)
        w_imp = w_imp / s_imp

        grp = grp.copy()
        grp["w_export"] = w_exp
        grp["w_import"] = w_imp
        return grp

    solar_df = (solar_df
                .groupby("jem_window", group_keys=False)
                .apply(_apply_weights))

    # ── Step 5: join Jemena 30-min kWh and allocate ───────────────────────────
    solar_df = solar_df.merge(
        jem[["import_kwh", "export_kwh"]],
        left_on="jem_window", right_index=True, how="left"
    )
    solar_df["import_kwh"] = solar_df["import_kwh"].fillna(0.0)
    solar_df["export_kwh"] = solar_df["export_kwh"].fillna(0.0)

    n_unmatched = solar_df["import_kwh"].isna().sum()
    if n_unmatched:
        print(f"  [load] WARNING: {n_unmatched} 5-min slots have no matching "
              f"Jemena window — treated as zero import/export.")

    # 5-min kWh allocations (energy-conserving by construction)
    solar_df["grid_import_kwh"] = solar_df["w_import"] * solar_df["import_kwh"]
    solar_df["grid_export_kwh"] = solar_df["w_export"] * solar_df["export_kwh"]

    # ── Step 6: compute load ──────────────────────────────────────────────────
    # N = (G − H) + J    [all in kW]
    import_kw = solar_df["grid_import_kwh"] * 12.0
    export_kw = solar_df["grid_export_kwh"] * 12.0
    solar_df["load_kw"]  = import_kw - export_kw + solar_df["solar_kw"]
    solar_df["load_kwh"] = solar_df["load_kw"] * (5.0 / 60.0)

    # ── Step 7: diagnostics ───────────────────────────────────────────────────
    neg = (solar_df["load_kw"] < 0).sum()
    if neg:
        neg_ts = solar_df.loc[solar_df["load_kw"] < 0, "timestamp"].head(5).tolist()
        print(f"  [load] WARNING: {neg:,} 5-min intervals with negative load "
              f"(first 5: {[str(t) for t in neg_ts]}). "
              f"Check Jemena data quality for those periods.")

    return solar_df.set_index("timestamp")[
        ["load_kw", "load_kwh", "grid_import_kwh", "grid_export_kwh"]
    ]




# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 4 — EV ALLOCATION TO 5-MIN
# ═══════════════════════════════════════════════════════════════════════════════

def ev_transactions_to_5min(
    transactions: pd.DataFrame,
    grid_5min: pd.DatetimeIndex,
) -> pd.Series:
    """
    Allocate EV charging session energy into 5-min end-of-interval buckets
    by proportional overlap.

    Uses end-of-interval convention: each bucket represents the 5-min window
    ending at its timestamp.
    """
    step = pd.Timedelta("5min")
    ev = pd.Series(0.0, index=grid_5min, name="ev_kwh")

    for row in transactions.itertuples(index=False):
        s      = row.start_ts
        e      = row.end_ts
        energy = float(row.energy_kwh)
        if energy <= 0:
            continue

        first_end = s.floor("5min") + step
        last_end  = e.ceil("5min")
        interval_ends = pd.date_range(first_end, last_end, freq="5min")
        if len(interval_ends) == 0:
            continue

        overlaps = np.array([
            max(0.0, (min(t, e) - max(t - step, s)).total_seconds())
            for t in interval_ends
        ], dtype=float)
        total = overlaps.sum()
        if total <= 0:
            continue

        alloc = energy * overlaps / total
        for t, a in zip(interval_ends, alloc):
            if t in ev.index:
                ev[t] += a

    return ev


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 5 — BUILD INTERVAL TRUTH
# ═══════════════════════════════════════════════════════════════════════════════

def build_interval_truth(
    import_csv: str,
    export_csv: str,
    solar_csv: str,
    ev_csv: str,
) -> pd.DataFrame:
    """
    Build interval_truth_5min: the full-range actual load dataset.

    Output columns (all kWh per 5-min interval, local civil time, tz-naive):
        timestamp
        grid_import_kwh     — Jemena import, solar-weighted 5-min allocation
        grid_export_kwh     — Jemena export, solar-weighted 5-min allocation
        pv_generation_kwh   — solar inverter reading × 5/60
        ev_kwh              — from EV transaction log (overlap-allocated)
        load_total_kwh      — (grid_import − grid_export + pv) per 5-min
        load_non_ev_kwh     — load_total − ev
    """
    print("\n[1/4] Loading Jemena data...")
    jem_raw = load_jemena_raw(import_csv, export_csv)
    print(f"      {len(jem_raw):,} 30-min intervals | "
          f"{jem_raw['interval_start'].min().date()} → "
          f"{jem_raw['interval_start'].max().date()}")

    print("\n[2/4] Loading solar data (local civil time, no DST conversion)...")
    solar_5min = load_solar_5min_local(solar_csv)
    print(f"      {len(solar_5min):,} 5-min intervals | "
          f"{solar_5min['timestamp'].min().date()} → "
          f"{solar_5min['timestamp'].max().date()}")

    print("\n[3/4] Loading EV transactions...")
    ev_tx = load_ev_transactions(ev_csv)
    print(f"      {len(ev_tx)} sessions | "
          f"{ev_tx['start_ts'].min().date()} → {ev_tx['start_ts'].max().date()} | "
          f"Total: {ev_tx['energy_kwh'].sum():.1f} kWh")

    # Output grid: overlap of Jemena (after shift) and solar, clipped to WINDOW
    jem_shifted_start = jem_raw["interval_start"].min() + pd.Timedelta(minutes=JEMENA_TIMESHIFT_MIN)
    jem_shifted_end   = jem_raw["interval_start"].max() + pd.Timedelta(minutes=JEMENA_TIMESHIFT_MIN + 30)

    grid_start = max(jem_shifted_start, solar_5min["timestamp"].min(), WINDOW_START).floor("D")
    grid_end   = min(jem_shifted_end,   solar_5min["timestamp"].max(), WINDOW_END).ceil("D")

    grid_5min = pd.date_range(grid_start, grid_end, freq="5min", inclusive="left")
    print(f"\n      Output grid: {grid_start.date()} → {grid_end.date()} "
          f"({len(grid_5min):,} 5-min intervals)")

    print("\n[4/4] Building load profile (solar-weighted distribution, shift=+60min DST)...")
    load_df = build_load_5min_solar_weighted(
        jem_raw, solar_5min, grid_5min, JEMENA_TIMESHIFT_MIN
    )

    # Solar kWh at 5-min (for pv_generation_kwh column — direct inverter reading)
    solar_kw_5  = solar_5min.set_index("timestamp")["solar_kw"]
    solar_kw_5  = solar_kw_5.reindex(grid_5min).ffill(limit=3).fillna(0.0)
    solar_kwh_5 = solar_kw_5 * (5.0 / 60.0)

    # EV allocation
    ev_kwh_5 = ev_transactions_to_5min(ev_tx, grid_5min).rename("ev_kwh")

    # Assemble — grid_import_kwh and grid_export_kwh come directly from the
    # solar-weighted allocation (energy-conserving; no separate interpolation needed)
    df = pd.DataFrame({
        "timestamp":         grid_5min,
        "grid_import_kwh":   load_df["grid_import_kwh"].values,
        "grid_export_kwh":   load_df["grid_export_kwh"].values,
        "pv_generation_kwh": solar_kwh_5.values,
        "ev_kwh":            ev_kwh_5.reindex(grid_5min).fillna(0.0).values,
        "load_total_kwh":    load_df["load_kwh"].values,
    })
    df["load_non_ev_kwh"] = df["load_total_kwh"] - df["ev_kwh"]

    _validate_interval_truth(df)
    return df


def _validate_interval_truth(df: pd.DataFrame) -> None:
    """Run physical consistency checks and print diagnostic summary."""
    print("\n  Validation:")

    neg_load = (df["load_total_kwh"] < -1e-6).sum()
    neg_pct  = 100 * neg_load / len(df)
    status   = "OK" if neg_pct < 1.0 else "WARNING"
    print(f"    [{status}] Negative load_total_kwh: {neg_load:,} intervals ({neg_pct:.2f}%)")

    neg_nev = (df["load_non_ev_kwh"] < -1e-6).sum()
    print(f"    [{'OK' if neg_nev == 0 else 'WARNING'}] "
          f"Negative load_non_ev_kwh: {neg_nev:,} intervals")

    pv_lt_exp = (df["pv_generation_kwh"] + 1e-6 < df["grid_export_kwh"]).sum()
    print(f"    [{'OK' if pv_lt_exp < 100 else 'WARNING'}] "
          f"PV < export intervals: {pv_lt_exp:,} (alignment check)")

    # Away period baseload check
    away = df[(df["timestamp"] >= AWAY_PERIOD_START) & (df["timestamp"] <= AWAY_PERIOD_END)]
    if len(away) > 0:
        away_kw = away["load_total_kwh"] / (5.0 / 60.0)
        away_mean = away_kw.mean()
        away_std  = away_kw.std()
        status = "OK" if BASELOAD_MIN_KW <= away_mean <= BASELOAD_MAX_KW else "WARNING"
        print(f"    [{status}] Away period (2–9 Jan 2021) mean load: "
              f"{away_mean:.3f} kW ± {away_std:.3f} kW "
              f"(expected {BASELOAD_MIN_KW}–{BASELOAD_MAX_KW} kW)")


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 6 — BUILD TYPICAL YEAR
# ═══════════════════════════════════════════════════════════════════════════════

def build_typical_year(truth: pd.DataFrame) -> pd.DataFrame:
    """
    Slot-average the interval truth into a synthetic CANONICAL_YEAR dataset.

    Slot keys:
        Solar:          (month, hour, minute)              — weather/season driven, no DOW
        Non-EV load:    (month, day-of-week, hour, minute) — DOW-sensitive
        EV load:        (month, day-of-week, hour, minute) — uses recent EV_AVERAGE_MONTHS
        PV generation:  (month, hour, minute)              — same as solar

    Lookback filtering:
        Non-EV load and PV use the most recent LOAD_AVERAGE_YEARS / SOLAR_AVERAGE_YEARS.
        EV uses the most recent EV_AVERAGE_MONTHS (EV charging history is short).

    Returns a DataFrame with 5-min timestamps for CANONICAL_YEAR.
    """
    # Canonical 5-min index for the output year
    canonical_idx = pd.date_range(
        start=f"{CANONICAL_YEAR}-01-01 00:05",
        end=f"{CANONICAL_YEAR}-12-31 23:55",
        freq="5min",
    )

    df = truth.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"])

    # ── Filter by lookback windows ──
    data_end = df["timestamp"].max()

    def _recent_years(n: int) -> pd.DataFrame:
        cutoff = data_end - pd.DateOffset(years=n)
        return df[df["timestamp"] > cutoff].copy()

    def _recent_months(n: int) -> pd.DataFrame:
        cutoff = data_end - pd.DateOffset(months=n)
        return df[df["timestamp"] > cutoff].copy()

    load_data  = _recent_years(LOAD_AVERAGE_YEARS)
    solar_data = _recent_years(SOLAR_AVERAGE_YEARS)
    ev_data    = _recent_months(EV_AVERAGE_MONTHS)

    print(f"\n  Typical year averaging windows:")
    print(f"    Non-EV load : {LOAD_AVERAGE_YEARS} years "
          f"({load_data['timestamp'].min().date()} → {load_data['timestamp'].max().date()}, "
          f"{len(load_data):,} rows)")
    print(f"    Solar PV    : {SOLAR_AVERAGE_YEARS} years "
          f"({solar_data['timestamp'].min().date()} → {solar_data['timestamp'].max().date()}, "
          f"{len(solar_data):,} rows)")
    print(f"    EV load     : {EV_AVERAGE_MONTHS} months "
          f"({ev_data['timestamp'].min().date()} → {ev_data['timestamp'].max().date()}, "
          f"{len(ev_data):,} rows)")

    # ── Slot-average functions ──
    def _add_solar_keys(d: pd.DataFrame) -> pd.DataFrame:
        t = d["timestamp"]
        d = d.copy()
        d["month"]  = t.dt.month
        d["hour"]   = t.dt.hour
        d["minute"] = t.dt.minute
        return d

    def _add_load_keys(d: pd.DataFrame) -> pd.DataFrame:
        t = d["timestamp"]
        d = d.copy()
        d["month"]  = t.dt.month
        d["dow"]    = t.dt.dayofweek   # 0=Monday
        d["hour"]   = t.dt.hour
        d["minute"] = t.dt.minute
        return d

    # Canonical index key table
    idx_df = pd.DataFrame({
        "timestamp": canonical_idx,
        "month":     canonical_idx.month,
        "dow":       canonical_idx.dayofweek,
        "hour":      canonical_idx.hour,
        "minute":    canonical_idx.minute,
    })

    # ── Solar / PV ──
    sol_keyed  = _add_solar_keys(solar_data)
    sol_mean   = (sol_keyed.groupby(["month", "hour", "minute"], as_index=False)
                           ["pv_generation_kwh"].mean())
    out = idx_df.merge(sol_mean, on=["month", "hour", "minute"], how="left")

    # ── Non-EV load ──
    load_keyed  = _add_load_keys(load_data)
    load_mean   = (load_keyed.groupby(["month", "dow", "hour", "minute"], as_index=False)
                             ["load_non_ev_kwh"].mean())
    out = out.merge(load_mean, on=["month", "dow", "hour", "minute"], how="left")

    # Fallback: if a DOW×month slot is empty, use month×time average
    missing_load = out["load_non_ev_kwh"].isna().sum()
    if missing_load:
        load_nodow = (load_keyed.groupby(["month", "hour", "minute"], as_index=False)
                                ["load_non_ev_kwh"].mean())
        fallback = idx_df.merge(load_nodow, on=["month", "hour", "minute"], how="left")
        out["load_non_ev_kwh"] = out["load_non_ev_kwh"].fillna(fallback["load_non_ev_kwh"])
        print(f"  [typical year] {missing_load} load slots filled via DOW fallback.")

    # ── EV load ──
    ev_keyed = _add_load_keys(ev_data)
    ev_mean  = (ev_keyed.groupby(["month", "dow", "hour", "minute"], as_index=False)
                        ["ev_kwh"].mean())
    out = out.merge(ev_mean, on=["month", "dow", "hour", "minute"], how="left")

    # Fill remaining NaN with 0
    for col in ["pv_generation_kwh", "load_non_ev_kwh", "ev_kwh"]:
        n_nan = out[col].isna().sum()
        if n_nan:
            print(f"  [typical year] {n_nan} remaining NaN in {col} — filled with 0.")
        out[col] = out[col].fillna(0.0).clip(lower=0.0)

    out["load_total_kwh"] = out["load_non_ev_kwh"] + out["ev_kwh"]

    return out[["timestamp", "pv_generation_kwh", "ev_kwh",
                "load_non_ev_kwh", "load_total_kwh"]].sort_values("timestamp")


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 7 — DIAGNOSTICS & SUMMARY
# ═══════════════════════════════════════════════════════════════════════════════

def _print_truth_summary(df: pd.DataFrame) -> None:
    df["year"] = pd.to_datetime(df["timestamp"]).dt.year

    print("\n" + "=" * 65)
    print("  INTERVAL TRUTH SUMMARY")
    print("=" * 65)
    print(f"  {'Column':<22} {'Total kWh':>12} {'Mean kW':>10}")
    print(f"  {'-'*22} {'-'*12} {'-'*10}")
    for col in ["grid_import_kwh", "grid_export_kwh", "pv_generation_kwh",
                "ev_kwh", "load_total_kwh", "load_non_ev_kwh"]:
        if col in df.columns:
            total   = df[col].sum()
            mean_kw = total / (len(df) * 5.0 / 60.0)
            print(f"  {col:<22} {total:>12,.1f} {mean_kw:>10.3f}")

    print(f"\n  By year:")
    for year, grp in df.groupby("year"):
        load_kwh = grp["load_total_kwh"].sum()
        pv_kwh   = grp["pv_generation_kwh"].sum()
        print(f"    {year}  load={load_kwh:,.0f} kWh  pv={pv_kwh:,.0f} kWh  "
              f"rows={len(grp):,}")
    print("=" * 65)


def _print_typical_summary(df: pd.DataFrame) -> None:
    months = ["Jan","Feb","Mar","Apr","May","Jun",
              "Jul","Aug","Sep","Oct","Nov","Dec"]
    df["month"] = pd.to_datetime(df["timestamp"]).dt.month

    print("\n" + "=" * 65)
    print(f"  TYPICAL YEAR SUMMARY (canonical year: {CANONICAL_YEAR})")
    print("=" * 65)
    print(f"  Annual PV generation   : {df['pv_generation_kwh'].sum():>9,.1f} kWh")
    print(f"  Annual non-EV load     : {df['load_non_ev_kwh'].sum():>9,.1f} kWh")
    print(f"  Annual EV load         : {df['ev_kwh'].sum():>9,.1f} kWh")
    print(f"  Annual total load      : {df['load_total_kwh'].sum():>9,.1f} kWh")
    print(f"\n  {'Month':<6} {'PV (kWh)':>10} {'Load (kWh)':>12} {'EV (kWh)':>10}")
    monthly = df.groupby("month")[["pv_generation_kwh","load_total_kwh","ev_kwh"]].sum()
    for m, row in monthly.iterrows():
        print(f"  {months[m-1]:<6} {row['pv_generation_kwh']:>10.1f} "
              f"{row['load_total_kwh']:>12.1f} {row['ev_kwh']:>10.1f}")
    print("=" * 65)


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 8 — ENTRY POINT
# ═══════════════════════════════════════════════════════════════════════════════

def main() -> int:
    import_csv = _cfg("JEMENA_IMPORT_CSV")
    export_csv = _cfg("JEMENA_EXPORT_CSV")
    solar_csv  = _cfg("SOLAR_CSV")
    ev_csv     = _cfg("EV_CSV")
    out_dir    = _cfg("OUT_DIR")

    print("=" * 65)
    print("  BATTERY MODEL DATA PIPELINE")
    print("  Method 3 — Solar-aggregated, midpoint-anchored (+60 min shift)")
    print("=" * 65)
    print(f"  Jemena import  : {import_csv}")
    print(f"  Jemena export  : {export_csv}")
    print(f"  Solar CSV      : {solar_csv}")
    print(f"  EV CSV         : {ev_csv}")
    print(f"  Output dir     : {out_dir}")
    print(f"  Date window    : {WINDOW_START.date()} → {(WINDOW_END - pd.Timedelta(days=1)).date()}")
    print(f"  Jemena shift   : +{JEMENA_TIMESHIFT_MIN} min")
    print(f"  Canonical year : {CANONICAL_YEAR}")

    # Check inputs
    missing = [p for p in [import_csv, export_csv, solar_csv, ev_csv]
               if not os.path.exists(p)]
    if missing:
        print("\nERROR: Missing input file(s):")
        for p in missing:
            print(f"  {p}")
        return 1

    _ensure_dir(out_dir)

    # ── Build interval truth ──
    truth = build_interval_truth(import_csv, export_csv, solar_csv, ev_csv)
    _print_truth_summary(truth)

    truth_path = os.path.join(out_dir, "interval_truth_5min.parquet")
    truth.to_parquet(truth_path, index=False)
    print(f"\n  Wrote: {truth_path}  ({len(truth):,} rows)")

    # ── Build typical year ──
    print("\nBuilding typical year...")
    typical = build_typical_year(truth)
    _print_typical_summary(typical)

    typical_path = os.path.join(out_dir, "typical_year_5min.parquet")
    typical.to_parquet(typical_path, index=False)
    print(f"\n  Wrote: {typical_path}  ({len(typical):,} rows)")

    print("\nPipeline complete.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
