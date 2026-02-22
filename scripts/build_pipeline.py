"""
build_pipeline.py
=================
Master pipeline script for the battery modelling tool.

Run from the project root:
    python scripts/build_pipeline.py

Steps
-----
  0. Fix battery_model.typical_year package export (one-time patch)
  1. Build interval_truth_5min.parquet  (Jemena + Solar + EV -> 5-min ground truth)
  2. Download AEMO TRADINGPRICE         (30-min VIC1 prices via nemosis)
  3. Expand prices to 5-min            (forward-fill)
  4. Split prices by year              (one parquet per calendar year)
  5. Build historical simulation files (prices joined with interval_truth, per year)
  6. Build typical year                (slot-averaged, for generic forward simulations)

Outputs
-------
  data/interval_truth_5min.parquet          <- ground truth (load, PV, EV, grid)
  data/historical/prices_5min_{year}.parquet
  data/historical/simulation_{year}.parquet <- prices + truth joined (where truth exists)
  data/typical_year_5min.parquet

Input files required (edit DATA_FILES below if paths differ)
-------------------------------------------------------------
  data/Jemena_import.csv
  data/Jemena_export.csv
  data/Solar_data.csv
  data/EV_charger_transactions.csv
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

import pandas as pd

# ---------------------------------------------------------------------------
# Project root on path
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


# ===========================================================================
# Configuration -- edit these if your file names or paths differ
# ===========================================================================

DATA_FILES = {
    "jemena_import": ROOT / "data" / "Jemena_import.csv",
    "jemena_export": ROOT / "data" / "Jemena_export.csv",
    "solar":         ROOT / "data" / "Solar_data.csv",
    "ev":            ROOT / "data" / "EV_charger_transactions.csv",
}

PRICE_START  = "2021/01/01 00:00:00"
PRICE_END    = "2026/01/01 00:00:00"
PRICE_YEARS  = list(range(2021, 2026))   # 2021 ... 2025

CACHE_DIR      = ROOT / "data" / "aemo_cache"
HISTORICAL_DIR = ROOT / "data" / "historical"
TRUTH_FILE     = ROOT / "data" / "interval_truth_5min.parquet"
TYPICAL_OUT    = ROOT / "data" / "typical_year_5min.parquet"

# Solar DST correction settings (established from earlier diagnosis work)
SOLAR_SHIFT_TO_INTERVAL_END = True
SOLAR_ASSUME_DST_ADJUSTED   = True
SOLAR_DST_CHANGEOVER_HOUR   = 4
SOLAR_TO_DST_NEUTRAL        = True

# Typical year averaging config
TYPICAL_PRICE_YEARS    = 1     # average last N years of prices
TYPICAL_EV_MONTHS      = 4     # average last N months of EV load
TYPICAL_NON_EV_YEARS   = 1     # average last N years of non-EV load
TYPICAL_INCLUDE_DOW    = True
TYPICAL_CANONICAL_YEAR = 2021


# ===========================================================================
# Helpers
# ===========================================================================

def step(n: int | str, label: str) -> None:
    bar = "=" * 60
    print(f"\n{bar}\nStep {n}: {label}\n{bar}")


def _check_input_files() -> list[str]:
    missing = []
    for name, path in DATA_FILES.items():
        if not path.exists():
            missing.append(f"  MISSING: {path}  (key: {name})")
    return missing


# ===========================================================================
# Step 0 -- Fix typical_year __init__ if needed
# ===========================================================================

def _ensure_typical_year_init() -> None:
    init_path = ROOT / "battery_model" / "typical_year" / "__init__.py"
    content = init_path.read_text(encoding="utf-8") if init_path.exists() else ""
    required = "from battery_model.typical_year.builder import TypicalYearConfig, build_typical_year\n"
    if "TypicalYearConfig" not in content:
        print(f"  [patch] Writing exports to {init_path}")
        with init_path.open("a", encoding="utf-8") as fh:
            fh.write(required)


# ===========================================================================
# Step 1 -- Build interval truth
# ===========================================================================

def build_interval_truth() -> pd.DataFrame:
    """
    Merge Jemena (split import/export format), Solar and EV into a single
    5-minute ground-truth table, then save to TRUTH_FILE.
    """
    from battery_model.data.jemena import load_jemena_split_to_5min
    from battery_model.data.solar import solar_to_5min
    from battery_model.data.ev import transactions_to_5min_series
    from battery_model.utils import ensure_monotonic_unique

    print("  Loading Jemena (split import/export files) -> 5-min ...")
    jem5 = load_jemena_split_to_5min(
        str(DATA_FILES["jemena_import"]),
        str(DATA_FILES["jemena_export"]),
    )
    print(f"  Jemena: {len(jem5):,} rows  ({jem5['timestamp'].min()} -> {jem5['timestamp'].max()})")

    print("  Loading Solar -> 5-min ...")
    sol5 = solar_to_5min(
        str(DATA_FILES["solar"]),
        shift_to_interval_end=SOLAR_SHIFT_TO_INTERVAL_END,
        assume_dst_adjusted=SOLAR_ASSUME_DST_ADJUSTED,
        dst_changeover_hour=SOLAR_DST_CHANGEOVER_HOUR,
        to_dst_neutral=SOLAR_TO_DST_NEUTRAL,
    )
    print(f"  Solar:  {len(sol5):,} rows  ({sol5['timestamp'].min()} -> {sol5['timestamp'].max()})")

    print("  Loading EV transactions -> 5-min ...")
    ev5 = transactions_to_5min_series(str(DATA_FILES["ev"]))
    print(f"  EV:     {len(ev5):,} rows  ({ev5['timestamp'].min()} -> {ev5['timestamp'].max()})")

    # Merge -- Jemena is the spine (it defines the billing timeline)
    df = (
        jem5
        .merge(sol5, on="timestamp", how="left")
        .merge(ev5, on="timestamp", how="left")
    )

    df["pv_generation_kwh"] = df["pv_generation_kwh"].fillna(0.0)
    df["ev_kwh"]            = df["ev_kwh"].fillna(0.0)

    # Derived load columns
    df["load_total_kwh"]  = df["grid_import_kwh"] + df["pv_generation_kwh"] - df["grid_export_kwh"]
    df["load_non_ev_kwh"] = df["load_total_kwh"] - df["ev_kwh"]

    # Warn on physical inconsistencies; clip but don't silently hide
    pv_lt_export = (df["pv_generation_kwh"] + 1e-9 < df["grid_export_kwh"]).sum()
    if pv_lt_export:
        warnings.warn(
            f"{pv_lt_export} intervals where pv_generation_kwh < grid_export_kwh "
            "(solar/Jemena alignment may still be off)",
            UserWarning,
        )

    for col in ("load_total_kwh", "load_non_ev_kwh"):
        neg = (df[col] < -1e-6).sum()
        if neg:
            warnings.warn(
                f"{neg} rows have materially negative {col} -- clipping to 0",
                UserWarning,
            )
        df[col] = df[col].clip(lower=0.0)

    df = ensure_monotonic_unique(df, "timestamp")

    TRUTH_FILE.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(TRUTH_FILE, index=False)
    print(f"  Wrote: {TRUTH_FILE}  ({len(df):,} rows)")
    print(
        f"  Totals -> import: {df['grid_import_kwh'].sum():.1f} kWh  "
        f"export: {df['grid_export_kwh'].sum():.1f} kWh  "
        f"pv: {df['pv_generation_kwh'].sum():.1f} kWh  "
        f"ev: {df['ev_kwh'].sum():.1f} kWh"
    )
    return df


# ===========================================================================
# Step 2 -- Download AEMO prices
# ===========================================================================

def download_prices() -> pd.DataFrame:
    from nemosis import dynamic_data_compiler

    print(f"  Fetching TRADINGPRICE {PRICE_START} -> {PRICE_END} (VIC1 only)")
    print("  (Using local cache where available -- cached months will be fast)")

    df = dynamic_data_compiler(
        start_time=PRICE_START,
        end_time=PRICE_END,
        table_name="TRADINGPRICE",
        raw_data_location=str(CACHE_DIR),
    )

    df = df[df["REGIONID"] == "VIC1"].copy()
    df["timestamp"]      = pd.to_datetime(df["SETTLEMENTDATE"])
    df["spot_price_kwh"] = df["RRP"] / 1000.0   # $/MWh -> $/kWh

    df = (
        df[["timestamp", "spot_price_kwh"]]
        .sort_values("timestamp")
        .reset_index(drop=True)
    )
    print(f"  Downloaded {len(df):,} 30-min VIC1 rows")
    return df


# ===========================================================================
# Step 3 -- Expand to 5-min
# ===========================================================================

def normalise_to_5min(df30: pd.DataFrame) -> pd.DataFrame:
    df = df30.copy().set_index("timestamp").sort_index()
    full_index = pd.date_range(df.index.min(), df.index.max(), freq="5min")
    df5 = df.reindex(full_index).ffill()

    if df5.isna().any().any():
        raise ValueError("NaNs remain after ffill -- check boundary conditions in raw data")

    df5 = df5.reset_index().rename(columns={"index": "timestamp"})
    print(
        f"  Expanded to {len(df5):,} 5-min rows  "
        f"({df5['timestamp'].min()} -> {df5['timestamp'].max()})"
    )
    return df5


# ===========================================================================
# Step 4 -- Split by year
# ===========================================================================

def split_by_year(df5: pd.DataFrame) -> dict[int, pd.DataFrame]:
    df5 = df5.copy()
    df5["timestamp"] = pd.to_datetime(df5["timestamp"])
    parts: dict[int, pd.DataFrame] = {}
    for year in PRICE_YEARS:
        mask = (df5["timestamp"] >= f"{year}-01-01") & (df5["timestamp"] < f"{year + 1}-01-01")
        parts[year] = df5[mask].reset_index(drop=True)
        out = HISTORICAL_DIR / f"prices_5min_{year}.parquet"
        parts[year].to_parquet(out, index=False)
        print(f"  {year}: {len(parts[year]):,} rows  -> {out.name}")
    return parts


# ===========================================================================
# Step 5 -- Build historical simulation files
# ===========================================================================

def build_simulation_files(
    yearly_prices: dict[int, pd.DataFrame],
    truth: pd.DataFrame,
) -> None:
    truth = truth.copy()
    truth["timestamp"] = pd.to_datetime(truth["timestamp"])

    for year, df_year in yearly_prices.items():
        truth_year = truth[
            (truth["timestamp"] >= f"{year}-01-01") &
            (truth["timestamp"] <  f"{year + 1}-01-01")
        ].copy()

        out = HISTORICAL_DIR / f"simulation_{year}.parquet"

        if truth_year.empty:
            sim = df_year.copy()
            sim["note"] = "no_load_truth_available"
            print(f"  {year}: no interval_truth data -> prices-only file")
        else:
            sim = df_year.merge(truth_year, on="timestamp", how="inner")
            print(f"  {year}: {len(sim):,} rows (prices + load truth)  OK")

        sim.to_parquet(out, index=False)
        print(f"         -> {out.name}")


# ===========================================================================
# Step 6 -- Build typical year
# ===========================================================================

def build_typical(prices_5min: pd.DataFrame, truth: pd.DataFrame) -> None:
    from battery_model.typical_year import TypicalYearConfig, build_typical_year

    required = {"timestamp", "ev_kwh", "load_non_ev_kwh"}
    missing  = required - set(truth.columns)
    if missing:
        raise ValueError(
            f"interval_truth is missing columns needed for typical year: {missing}"
        )

    cfg = TypicalYearConfig(
        price_years=TYPICAL_PRICE_YEARS,
        ev_months=TYPICAL_EV_MONTHS,
        non_ev_years=TYPICAL_NON_EV_YEARS,
        include_dow=TYPICAL_INCLUDE_DOW,
        canonical_year=TYPICAL_CANONICAL_YEAR,
    )
    print(f"  Config: {cfg}")

    typical = build_typical_year(prices_5min, truth, cfg)
    typical.to_parquet(TYPICAL_OUT, index=False)
    print(f"  Wrote: {TYPICAL_OUT}  ({len(typical):,} rows)")
    print(typical.describe().to_string())


# ===========================================================================
# Main
# ===========================================================================

def main() -> None:

    # Step 0 -- package setup
    step(0, "Checking package setup")
    _ensure_typical_year_init()
    print("  battery_model.typical_year exports OK")

    # Validate input files before doing any work
    missing_inputs = _check_input_files()
    if missing_inputs:
        print("\nERROR: Required input files not found:")
        for m in missing_inputs:
            print(m)
        print(
            "\nUpdate the DATA_FILES dict at the top of this script if your paths differ.\n"
            "Expected files:\n"
            "  data/Jemena_import.csv\n"
            "  data/Jemena_export.csv\n"
            "  data/Solar_data.csv\n"
            "  data/EV_charger_transactions.csv"
        )
        sys.exit(1)
    print("  All input files present")

    HISTORICAL_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    # Step 1 -- interval truth
    step(1, "Build interval_truth_5min.parquet (Jemena + Solar + EV)")
    truth = build_interval_truth()

    # Step 2 -- download prices
    step(2, "Download AEMO TRADINGPRICE (30-min, VIC1)")
    df30 = download_prices()

    # Step 3 -- expand to 5-min
    step(3, "Expand to 5-minute resolution (forward-fill)")
    df5 = normalise_to_5min(df30)

    combined_out = HISTORICAL_DIR / "prices_5min_combined.parquet"
    df5.to_parquet(combined_out, index=False)
    print(f"  Wrote combined: {combined_out.name}")

    # Step 4 -- split by year
    step(4, "Split prices into per-year files")
    yearly_prices = split_by_year(df5)

    # Step 5 -- historical simulation files
    step(5, "Build historical simulation files (prices + interval_truth)")
    build_simulation_files(yearly_prices, truth)

    # Step 6 -- typical year
    step(6, "Build typical year (slot-averaged)")
    build_typical(df5, truth)

    # Summary
    step("DONE", "Pipeline complete -- output summary")
    candidates = (
        [TRUTH_FILE, combined_out]
        + [HISTORICAL_DIR / f"prices_5min_{y}.parquet" for y in PRICE_YEARS]
        + [HISTORICAL_DIR / f"simulation_{y}.parquet"  for y in PRICE_YEARS]
        + [TYPICAL_OUT]
    )
    for p in candidates:
        if p.exists():
            size = f"{p.stat().st_size / 1_048_576:.1f} MB"
            print(f"  {size:>8}  {p.relative_to(ROOT)}")
        else:
            print(f"  {'MISSING':>8}  {p.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
