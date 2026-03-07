"""
daily_summary.py
================
Builds a daily summary table from interval_truth_5min.parquet:

    Day | Jemena Import (kWh) | Jemena Export (kWh) | Solar Generation (kWh) | Calculated Load (kWh)

Usage:
    python scripts\daily_summary.py
    python scripts\daily_summary.py --parquet C:\\other\\path\\interval_truth_5min.parquet
    python scripts\daily_summary.py --start 2023-01-01 --end 2023-03-31
    python scripts\daily_summary.py --csv    (saves daily_summary.csv alongside parquet)
"""

from __future__ import annotations

import argparse
import os
import sys

import pandas as pd

DEFAULT_PARQUET = r"C:\dev\battery-tool\data\interval_truth_5min.parquet"


def main():
    ap = argparse.ArgumentParser(description="Daily summary table from interval_truth_5min.")
    ap.add_argument("--parquet", default=DEFAULT_PARQUET)
    ap.add_argument("--start",   default=None, help="Filter from date (YYYY-MM-DD)")
    ap.add_argument("--end",     default=None, help="Filter to date inclusive (YYYY-MM-DD)")
    ap.add_argument("--csv",     action="store_true", help="Save daily_summary.csv")
    args = ap.parse_args()

    if not os.path.exists(args.parquet):
        print(f"ERROR: File not found: {args.parquet}")
        sys.exit(1)

    df = pd.read_parquet(args.parquet)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df["day"]       = df["timestamp"].dt.date

    if args.start:
        df = df[df["day"] >= pd.Timestamp(args.start).date()]
    if args.end:
        df = df[df["day"] <= pd.Timestamp(args.end).date()]

    daily = (
        df.groupby("day")
        .agg(
            jemena_import_kwh   = ("grid_import_kwh",   "sum"),
            jemena_export_kwh   = ("grid_export_kwh",   "sum"),
            solar_generation_kwh= ("pv_generation_kwh", "sum"),
            calculated_load_kwh = ("load_total_kwh",    "sum"),
        )
        .reset_index()
    )

    daily["day"] = daily["day"].astype(str)

    # Checksum: import - export + solar - load  (should be ~0 by construction)
    daily["checksum_kwh"] = (
        daily["jemena_import_kwh"]
        - daily["jemena_export_kwh"]
        + daily["solar_generation_kwh"]
        - daily["calculated_load_kwh"]
    )

    # Print to console
    header = (f"{'Day':<12}  {'Import (kWh)':>14}  {'Export (kWh)':>14}  "
              f"{'Solar (kWh)':>12}  {'Load (kWh)':>12}  {'Check':>12}")
    sep    = "─" * len(header)
    print(sep)
    print(header)
    print(sep)
    for _, r in daily.iterrows():
        flag = " !" if abs(r["checksum_kwh"]) > 0.001 else ""
        print(f"{r['day']:<12}  {r['jemena_import_kwh']:>14.3f}  "
              f"{r['jemena_export_kwh']:>14.3f}  "
              f"{r['solar_generation_kwh']:>12.3f}  "
              f"{r['calculated_load_kwh']:>12.3f}  "
              f"{r['checksum_kwh']:>+12.6f}{flag}")
    print(sep)

    # Totals row
    totals = daily[["jemena_import_kwh","jemena_export_kwh",
                    "solar_generation_kwh","calculated_load_kwh",
                    "checksum_kwh"]].sum()
    print(f"{'TOTAL':<12}  {totals['jemena_import_kwh']:>14.3f}  "
          f"{totals['jemena_export_kwh']:>14.3f}  "
          f"{totals['solar_generation_kwh']:>12.3f}  "
          f"{totals['calculated_load_kwh']:>12.3f}  "
          f"{totals['checksum_kwh']:>+12.6f}")
    print(sep)

    n_nonzero = (daily["checksum_kwh"].abs() > 0.001).sum()
    print(f"\n  {len(daily)} days  |  non-zero checksums (>0.001 kWh): {n_nonzero}")

    if args.csv:
        out_path = os.path.join(os.path.dirname(args.parquet), "daily_summary.csv")
        daily.to_csv(out_path, index=False)
        print(f"  Saved: {out_path}")


if __name__ == "__main__":
    sys.exit(main())
