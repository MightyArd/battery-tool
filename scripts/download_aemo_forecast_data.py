"""
download_aemo_forecast_data.py
==============================

Downloads AEMO actual dispatch prices and pre-dispatch price forecasts
using NEMOSIS and NEMSEER, then produces a merged dataset suitable for
realistic (imperfect foresight) Amber-style battery simulation.

Design:
    - Downloads and processes data YEAR BY YEAR, saving checkpoint files
      after each year. If the script crashes, re-running it skips any
      year whose checkpoint already exists.
    - Produces a SINGLE COMBINED output file at the end, matching the
      format expected by the battery model (one contiguous time series
      with a spot_price_kwh column and forecast columns).
    - Raw AEMO data is cached by NEMOSIS/NEMSEER in their respective
      cache directories (monthly ZIPs). These libraries skip files
      that already exist in the cache.

Prerequisites:
    pip install nemosis nemseer pandas pyarrow

Usage:
    python download_aemo_forecast_data.py
    python download_aemo_forecast_data.py --region VIC1 --start 2021 --end 2023
    python download_aemo_forecast_data.py --region NSW1 --start 2022 --end 2022

Output:
    ./aemo_data/checkpoints/actuals_{year}_{region}.parquet
    ./aemo_data/checkpoints/forecasts_{year}_{region}.parquet
    ./aemo_data/checkpoints/merged_{year}_{region}.parquet
        Per-year intermediate files (crash resilience)

    ./aemo_data/forecast_prices_5min_{region}_{start}-{end}.parquet
        FINAL OUTPUT - single file for battery model consumption.
        Columns:
            timestamp               pd.Timestamp (5-min intervals)
            actual_price_kwh        actual dispatch price ($/kWh)
            forecast_midnight_kwh   day-ahead forecast from ~midnight run
            forecast_4h_ahead_kwh   forecast from ~4 hours before interval
            forecast_1h_ahead_kwh   forecast from ~1 hour before interval
            year                    int (for filtering)

Notes:
    - Pre-dispatch forecast data is LARGE. Each year requires several GB
      of raw cache and 15-30+ minutes to download per year.
    - NEMOSIS and NEMSEER both cache raw downloads. Re-running after a
      crash will not re-download cached months.
    - The "midnight forecast" is the one most relevant to your
      MPCArbitrageEngine day planner - it approximates what Amber's
      SmartShift algorithm would see at the start of each trading day.

Author: Generated for battery-tool project
"""

import argparse
import logging
import warnings
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)
logging.getLogger("nemosis").setLevel(logging.WARNING)
logging.getLogger("nemseer").setLevel(logging.WARNING)


# =========================================================================
# 1. Download actual 5-minute dispatch prices (one year)
# =========================================================================

def download_actuals_year(year: int, region: str,
                          cache_dir: str) -> pd.DataFrame:
    """Download actual 5-minute dispatch prices for a single year."""
    from nemosis import dynamic_data_compiler

    start = f"{year}/01/01 00:00:00"
    end = f"{year + 1}/01/01 00:00:00"

    logger.info(f"  NEMOSIS: downloading actuals for {year} ...")
    df = dynamic_data_compiler(
        start, end,
        "DISPATCHPRICE",
        cache_dir,
        filter_cols=["REGIONID", "INTERVENTION"],
        filter_values=([region], [0]),
        fformat="parquet",
    )

    if df is None or len(df) == 0:
        raise RuntimeError(f"No actual price data returned for {year}")

    df = df[["SETTLEMENTDATE", "REGIONID", "RRP"]].copy()
    df.rename(columns={
        "SETTLEMENTDATE": "timestamp",
        "RRP": "actual_price_mwh",
    }, inplace=True)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = (df.sort_values("timestamp")
            .drop_duplicates(subset=["timestamp"], keep="last")
            .reset_index(drop=True))

    logger.info(f"    -> {len(df):,} intervals")
    return df


# =========================================================================
# 2. Download pre-dispatch price forecasts (one year, month by month)
# =========================================================================

def download_forecasts_year(year: int, region: str,
                            cache_dir: str) -> pd.DataFrame:
    """Download 30-min pre-dispatch price forecasts for a single year.

    Processes month-by-month to keep peak memory manageable.
    Each pre-dispatch run (every 30 min) produces forecasts for every
    30-min trading interval through to end of next trading day.
    """
    from nemseer import compile_data, download_raw_data, generate_runtimes

    monthly_dfs = []

    for month in range(1, 13):
        start = f"{year}/{month:02d}/01 00:00:00"
        if month == 12:
            end = f"{year + 1}/01/01 00:00:00"
        else:
            end = f"{year}/{month + 1:02d}/01 00:00:00"

        logger.info(f"  NEMSEER: {year}-{month:02d}  (download + compile) ...")

        try:
            # Download raw CSVs to cache (skips if already present)
            download_raw_data(
                "PREDISPATCH", "PRICE",
                cache_dir,
                forecasted_start=start,
                forecasted_end=end,
            )

            # Generate valid run-time window for this forecasted period
            run_start, run_end = generate_runtimes(start, end, "PREDISPATCH")

            # Compile cached data into a dict of DataFrames / xarray
            data = compile_data(
                run_start, run_end,
                start, end,
                "PREDISPATCH", "PRICE",
                raw_cache=cache_dir,
            )

            if "PRICE" not in data or data["PRICE"] is None:
                logger.warning(f"    No PRICE table returned for {year}-{month:02d}")
                continue

            df = data["PRICE"]
            # Handle xarray Dataset if returned
            if hasattr(df, "to_dataframe"):
                df = df.to_dataframe().reset_index()

            # Filter to region of interest
            if "REGIONID" in df.columns:
                df = df[df["REGIONID"] == region].copy()

            if len(df) > 0:
                monthly_dfs.append(df)
                logger.info(f"    -> {len(df):,} forecast rows")
            else:
                logger.warning(f"    Empty after region filter for {year}-{month:02d}")

        except Exception as e:
            logger.error(f"    FAILED {year}-{month:02d}: {e}")

    if not monthly_dfs:
        raise RuntimeError(f"No pre-dispatch data downloaded for {year}")

    forecasts = pd.concat(monthly_dfs, ignore_index=True)

    # --- Standardise column names ---
    # NEMSEER returns: PREDISPATCH_RUN_DATETIME (run time),
    #                  DATETIME (forecasted interval)
    forecasts.rename(columns={
        "PREDISPATCH_RUN_DATETIME": "run_time",
        "DATETIME": "forecasted_time",
    }, inplace=True)

    for col in ["run_time", "forecasted_time"]:
        if col in forecasts.columns:
            forecasts[col] = pd.to_datetime(forecasts[col])

    keep = [c for c in ["run_time", "forecasted_time", "REGIONID", "RRP"]
            if c in forecasts.columns]
    forecasts = forecasts[keep].sort_values(
        ["forecasted_time", "run_time"]
    ).reset_index(drop=True)

    logger.info(f"  Total forecast rows for {year}: {len(forecasts):,}")
    return forecasts


# =========================================================================
# 3. Extract forecast at specific lead-time horizons
# =========================================================================

def _extract_horizon(forecasts: pd.DataFrame,
                     min_ahead_h: float, max_ahead_h: float) -> pd.Series:
    """For each forecasted interval, pick the most recent forecast run
    within the given ahead-time window.

    Returns a Series indexed by forecasted_time with values = RRP.
    """
    df = forecasts.copy()
    df["ahead_h"] = (
        df["forecasted_time"] - df["run_time"]
    ).dt.total_seconds() / 3600.0

    df = df[(df["ahead_h"] >= min_ahead_h) & (df["ahead_h"] <= max_ahead_h)]
    if df.empty:
        return pd.Series(dtype=float, name="RRP")

    # Smallest ahead_h = most recent run within window = best available
    df = df.sort_values("ahead_h")
    best = df.groupby("forecasted_time")["RRP"].first()
    return best


def _extract_midnight(forecasts: pd.DataFrame) -> pd.Series:
    """Extract the day-ahead forecast from the ~midnight pre-dispatch run.

    For each calendar day, takes forecasts from runs between 22:00 the
    night before and 01:30 on the day itself (covering the range of
    "overnight" runs). Uses the latest such run per interval.

    This approximates what an Amber-style day planner would see.
    """
    df = forecasts.copy()
    df["fc_date"] = df["forecasted_time"].dt.date
    df["run_hour"] = df["run_time"].dt.hour
    df["run_date"] = df["run_time"].dt.date

    results = []
    for fc_date in sorted(df["fc_date"].unique()):
        prev_date = (pd.Timestamp(fc_date) - timedelta(days=1)).date()
        day_fc = df[df["fc_date"] == fc_date]

        # Runs from late previous night or very early this morning
        midnight_mask = (
            ((day_fc["run_date"] == prev_date) & (day_fc["run_hour"] >= 22)) |
            ((day_fc["run_date"] == fc_date) & (day_fc["run_hour"] <= 1))
        )
        runs = day_fc[midnight_mask]

        if runs.empty:
            # Fall back: earliest available run for this day
            runs = day_fc

        # Latest midnight-ish run per forecasted interval
        latest = (runs.sort_values("run_time")
                      .groupby("forecasted_time")["RRP"]
                      .last())
        results.append(latest)

    if not results:
        return pd.Series(dtype=float, name="RRP")
    return pd.concat(results)


# =========================================================================
# 4. Merge actuals + forecasts into a single 5-min dataset
# =========================================================================

def build_merged_year(actuals: pd.DataFrame,
                      forecasts: pd.DataFrame,
                      year: int) -> pd.DataFrame:
    """Merge actual 5-min prices with forecast horizons for one year."""
    logger.info(f"  Extracting forecast horizons for {year} ...")

    midnight = _extract_midnight(forecasts)
    h4 = _extract_horizon(forecasts, min_ahead_h=3.0, max_ahead_h=6.0)
    h1 = _extract_horizon(forecasts, min_ahead_h=0.4, max_ahead_h=2.0)

    # Start from 5-min actuals
    merged = actuals[["timestamp", "actual_price_mwh"]].copy()
    merged["timestamp"] = pd.to_datetime(merged["timestamp"]).dt.as_unit("ns")
    merged = merged.sort_values("timestamp").reset_index(drop=True)

    # Forecasts are 30-min; forward-fill onto 5-min grid via merge_asof
    for series, name in [(midnight, "forecast_midnight_mwh"),
                         (h4, "forecast_4h_ahead_mwh"),
                         (h1, "forecast_1h_ahead_mwh")]:
        if series.empty:
            merged[name] = np.nan
            continue

        fc_df = series.reset_index()
        fc_df.columns = ["timestamp", name]
        fc_df["timestamp"] = pd.to_datetime(fc_df["timestamp"]).dt.as_unit("ns")
        fc_df = fc_df.sort_values("timestamp")

        merged = pd.merge_asof(
            merged, fc_df,
            on="timestamp",
            direction="backward",
        )

    # $/MWh -> $/kWh
    for mwh_col in [c for c in merged.columns if c.endswith("_mwh")]:
        kwh_col = mwh_col.replace("_mwh", "_kwh")
        merged[kwh_col] = merged[mwh_col] / 1000.0

    merged["year"] = year
    merged = merged.sort_values("timestamp").reset_index(drop=True)

    # --- Print accuracy stats ---
    for fc_col in ["forecast_midnight_mwh", "forecast_4h_ahead_mwh",
                    "forecast_1h_ahead_mwh"]:
        if fc_col not in merged.columns:
            continue
        valid = merged.dropna(subset=[fc_col, "actual_price_mwh"])
        if len(valid) == 0:
            continue
        err = valid[fc_col] - valid["actual_price_mwh"]
        mae = err.abs().mean()
        rmse = np.sqrt((err ** 2).mean())
        bias = err.mean()
        corr = valid[[fc_col, "actual_price_mwh"]].corr().iloc[0, 1]
        label = fc_col.replace("forecast_", "").replace("_mwh", "")
        logger.info(
            f"    {label:15s}  MAE={mae:7.1f} $/MWh  "
            f"RMSE={rmse:8.1f}  Bias={bias:+7.1f}  r={corr:.3f}  "
            f"(n={len(valid):,})"
        )

    return merged


# =========================================================================
# 5. Main pipeline - year-by-year with checkpoints
# =========================================================================

def process_year(year: int, region: str,
                 nemosis_cache: str, nemseer_cache: str,
                 checkpoint_dir: Path) -> pd.DataFrame:
    """Download, process and checkpoint a single year.

    Returns the merged 5-min DataFrame for this year.
    Skips downloading if checkpoint files already exist.
    """
    ckpt_merged = checkpoint_dir / f"merged_{year}_{region}.parquet"
    ckpt_actuals = checkpoint_dir / f"actuals_{year}_{region}.parquet"
    ckpt_forecasts = checkpoint_dir / f"forecasts_{year}_{region}.parquet"

    # --- Check if fully done ---
    if ckpt_merged.exists():
        logger.info(f"[{year}] Checkpoint exists - loading {ckpt_merged.name}")
        return pd.read_parquet(ckpt_merged)

    # --- Actuals ---
    if ckpt_actuals.exists():
        logger.info(f"[{year}] Loading cached actuals checkpoint")
        actuals = pd.read_parquet(ckpt_actuals)
    else:
        logger.info(f"[{year}] Downloading actuals ...")
        actuals = download_actuals_year(year, region, nemosis_cache)
        actuals.to_parquet(ckpt_actuals, index=False)
        logger.info(f"[{year}] Actuals checkpoint saved -> {ckpt_actuals.name}")

    # --- Forecasts ---
    if ckpt_forecasts.exists():
        logger.info(f"[{year}] Loading cached forecasts checkpoint")
        forecasts = pd.read_parquet(ckpt_forecasts)
    else:
        logger.info(f"[{year}] Downloading pre-dispatch forecasts ...")
        forecasts = download_forecasts_year(year, region, nemseer_cache)
        forecasts.to_parquet(ckpt_forecasts, index=False)
        logger.info(f"[{year}] Forecasts checkpoint saved -> {ckpt_forecasts.name}")

    # --- Merge ---
    logger.info(f"[{year}] Building merged dataset ...")
    merged = build_merged_year(actuals, forecasts, year)
    merged.to_parquet(ckpt_merged, index=False)
    logger.info(f"[{year}] Merged checkpoint saved -> {ckpt_merged.name}")

    return merged


def main():
    parser = argparse.ArgumentParser(
        description="Download AEMO forecast + actual prices for battery modelling"
    )
    parser.add_argument(
        "--region", default="VIC1",
        help="NEM region (default: VIC1). Options: NSW1, QLD1, VIC1, SA1, TAS1",
    )
    parser.add_argument("--start", type=int, default=2021,
                        help="Start year (default: 2021)")
    parser.add_argument("--end", type=int, default=2023,
                        help="End year inclusive (default: 2023)")
    parser.add_argument("--output-dir", default="./aemo_data",
                        help="Output directory (default: ./aemo_data)")
    parser.add_argument("--nemosis-cache", default="./nemosis_cache",
                        help="NEMOSIS raw data cache directory")
    parser.add_argument("--nemseer-cache", default="./nemseer_cache",
                        help="NEMSEER raw data cache directory")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    checkpoint_dir = output_dir / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    Path(args.nemosis_cache).mkdir(parents=True, exist_ok=True)
    Path(args.nemseer_cache).mkdir(parents=True, exist_ok=True)

    years = list(range(args.start, args.end + 1))

    logger.info(f"Region: {args.region}")
    logger.info(f"Years:  {years}")
    logger.info(f"Output: {output_dir}")
    logger.info("")

    # --- Process each year (with checkpoints) ---
    year_dfs = []
    for year in years:
        logger.info(f"{'='*60}")
        logger.info(f"  YEAR {year}")
        logger.info(f"{'='*60}")
        df = process_year(
            year, args.region,
            args.nemosis_cache, args.nemseer_cache,
            checkpoint_dir,
        )
        year_dfs.append(df)

    # --- Combine into single output file ---
    logger.info(f"\n{'='*60}")
    logger.info("  COMBINING YEARS INTO FINAL OUTPUT")
    logger.info(f"{'='*60}")

    combined = pd.concat(year_dfs, ignore_index=True)
    combined = combined.sort_values("timestamp").reset_index(drop=True)

    # Select columns in a clean order for model consumption
    output_cols = ["timestamp", "year",
                   "actual_price_mwh", "actual_price_kwh",
                   "forecast_midnight_mwh", "forecast_midnight_kwh",
                   "forecast_4h_ahead_mwh", "forecast_4h_ahead_kwh",
                   "forecast_1h_ahead_mwh", "forecast_1h_ahead_kwh"]
    output_cols = [c for c in output_cols if c in combined.columns]
    combined = combined[output_cols]

    out_path = (output_dir /
                f"forecast_prices_5min_{args.region}_{args.start}-{args.end}.parquet")
    combined.to_parquet(out_path, index=False)

    size_mb = out_path.stat().st_size / (1024 * 1024)
    logger.info(f"\nFinal output: {out_path}")
    logger.info(f"  {len(combined):,} rows  |  {size_mb:.1f} MB")
    logger.info(f"  Date range: {combined['timestamp'].min()} -> "
                f"{combined['timestamp'].max()}")

    # --- Coverage stats ---
    for col in [c for c in combined.columns if c.startswith("forecast_")
                and c.endswith("_kwh")]:
        pct = combined[col].notna().mean() * 100
        logger.info(f"  {col}: {pct:.1f}% coverage")

    logger.info(
        f"\nTo use in your battery model:"
        f"\n  df = pd.read_parquet('{out_path}')"
        f"\n"
        f"\n  # Replace perfect-foresight price series with day-ahead forecast:"
        f"\n  prices = df.set_index('timestamp')['forecast_midnight_kwh']"
        f"\n"
        f"\n  # Or merge into your existing interval_truth dataset:"
        f"\n  truth = pd.read_parquet('data/interval_truth_5min.parquet')"
        f"\n  truth = truth.merge("
        f"\n      df[['timestamp', 'forecast_midnight_kwh']],"
        f"\n      on='timestamp', how='left'"
        f"\n  )"
    )


if __name__ == "__main__":
    main()
