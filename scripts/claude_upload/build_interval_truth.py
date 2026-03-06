from __future__ import annotations

import argparse
import pandas as pd

from battery_model.data.jemena import jemena_to_5min
from battery_model.data.ev import transactions_to_5min_series
from battery_model.data.solar import solar_to_5min
from battery_model.utils import ensure_monotonic_unique


def main():
    ap = argparse.ArgumentParser(description="Build 5-minute interval truth table from Jemena + EV + Solar.")
    ap.add_argument("--jemena_csv", required=True)
    ap.add_argument("--ev_csv", required=True)
    ap.add_argument("--solar_csv", required=True)
    ap.add_argument("--out", required=True)

    # Solar DST assumption controls (per requested assumptions)
    ap.add_argument("--solar_assume_dst_adjusted", action="store_true", default=True,
                    help="Assume solar timestamps are DST-adjusted (local civil time). Default: True")
    ap.add_argument("--solar_dst_changeover_hour", type=int, default=4,
                    help="Assumed DST changeover hour in solar timestamps (modelling bug). Default: 4")
    ap.add_argument("--solar_to_dst_neutral", action="store_true", default=True,
                    help="Convert solar timestamps back to DST-neutral time for alignment. Default: True")
    ap.add_argument("--solar_shift_to_interval_end", action="store_true", default=True,
                    help="If solar 'Time' is interval start, shift +30min to interval end. Default: True")

    args = ap.parse_args()

    # Load / normalise to 5-min
    jem5 = jemena_to_5min(args.jemena_csv)
    ev5 = transactions_to_5min_series(args.ev_csv)
    sol5 = solar_to_5min(
        args.solar_csv,
        shift_to_interval_end=args.solar_shift_to_interval_end,
        assume_dst_adjusted=args.solar_assume_dst_adjusted,
        dst_changeover_hour=args.solar_dst_changeover_hour,
        to_dst_neutral=args.solar_to_dst_neutral,
    )

    # Merge
    df = jem5.merge(sol5, on="timestamp", how="left").merge(ev5, on="timestamp", how="left")
    # TEMPORARY: restrict to known-complete Jemena period (calendar year 2024)
    df = df[(df["timestamp"] >= "2024-01-01") & (df["timestamp"] < "2025-01-01")].copy()

    df["pv_generation_kwh"] = df["pv_generation_kwh"].fillna(0.0)
    df["ev_kwh"] = df["ev_kwh"].fillna(0.0)

    # Derived fields (assuming jemena_to_5min provides grid_import_kwh and grid_export_kwh)
    # load_total_kwh = import + pv - export
    df["load_total_kwh"] = df["grid_import_kwh"] + df["pv_generation_kwh"] - df["grid_export_kwh"]
    # non-EV load = total load - ev load
    df["load_non_ev_kwh"] = df["load_total_kwh"] - df["ev_kwh"]

    # Physical consistency diagnostics (do NOT clamp silently; warn and clip only the derived load fields)
    pv_lt_export = (df["pv_generation_kwh"] + 1e-9 < df["grid_export_kwh"]).sum()
    if pv_lt_export:
        print(f"WARNING: {pv_lt_export} intervals where pv_generation_kwh < grid_export_kwh. Alignment likely still off.")

    for col in ["load_total_kwh", "load_non_ev_kwh"]:
        neg = (df[col] < -1e-6).sum()
        if neg:
            print(f"WARNING: {neg} rows have materially negative {col}. Clipping to 0. Check alignment/inputs.")
        df[col] = df[col].clip(lower=0.0)

    df = ensure_monotonic_unique(df, "timestamp")

    df.to_parquet(args.out, index=False)
    print("Wrote:", args.out)
    print("Rows:", len(df))
    print("Start/End:", df["timestamp"].min(), df["timestamp"].max())
    print(
        "Totals (kWh): import", df["grid_import_kwh"].sum(),
        "export", df["grid_export_kwh"].sum(),
        "pv", df["pv_generation_kwh"].sum(),
        "ev", df["ev_kwh"].sum()
    )


if __name__ == "__main__":
    main()
