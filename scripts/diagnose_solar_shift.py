
from __future__ import annotations

import argparse
from typing import List

import pandas as pd


def main():
    ap = argparse.ArgumentParser(
        description="Diagnose solar timestamp shift that best aligns PV with Jemena export (PV < export test)."
    )
    ap.add_argument("--jemena_csv", required=True, help="Path to Jemena CSV (wide 48 half-hours).")
    ap.add_argument("--solar_csv", required=True, help="Path to Solar CSV (Time, Total active power(kW)).")

    # Restrict to a known-complete window (defaults to 2024 as discussed)
    ap.add_argument("--start", default="2024-01-01", help="Inclusive start date (YYYY-MM-DD). Default: 2024-01-01")
    ap.add_argument("--end", default="2025-01-01", help="Exclusive end date (YYYY-MM-DD). Default: 2025-01-01")


    ap.add_argument(
        "--shifts",
        type=int,
        nargs="+",
        default=[-60, -30, -5, 0, 5, 30, 60],
        help="Minute shifts to test, space-separated. Example: --shifts -60 -30 0 30 60",
    )

    # Solar loader knobs (keep these explicit)
    ap.add_argument(
        "--solar_shift_to_interval_end",
        action="store_true",
        default=True,
        help="If solar 'Time' is interval start, shift +30min to interval end. Default: True",
    )
    ap.add_argument(
        "--solar_assume_dst_adjusted",
        action="store_true",
        default=True,
        help="Assume solar timestamps are DST-adjusted (local civil time). Default: True",
    )
    ap.add_argument(
        "--solar_dst_changeover_hour",
        type=int,
        default=4,
        help="Assumed DST changeover hour for solar timestamps (modelling bug). Default: 4",
    )
    ap.add_argument(
        "--solar_to_dst_neutral",
        action="store_true",
        default=True,
        help="Convert solar timestamps back to DST-neutral time for alignment. Default: True",
    )
    

    args = ap.parse_args()
    shifts = args.shifts

    # Imports from your project
    from battery_model.data.jemena import jemena_to_5min
    from battery_model.data.solar import solar_to_5min

    start = pd.Timestamp(args.start)
    end = pd.Timestamp(args.end)

    print("[Load] Jemena -> 5min")
    jem5 = jemena_to_5min(args.jemena_csv)
    if "timestamp" not in jem5.columns:
        raise ValueError("jemena_to_5min must return a 'timestamp' column.")
    if "grid_export_kwh" not in jem5.columns or "grid_import_kwh" not in jem5.columns:
        raise ValueError("jemena_to_5min must return 'grid_import_kwh' and 'grid_export_kwh' columns.")

    jem5 = jem5[(jem5["timestamp"] >= start) & (jem5["timestamp"] < end)].copy()

    print("[Load] Solar -> 5min")
    sol5 = solar_to_5min(
        args.solar_csv,
        shift_to_interval_end=args.solar_shift_to_interval_end,
        assume_dst_adjusted=args.solar_assume_dst_adjusted,
        dst_changeover_hour=args.solar_dst_changeover_hour,
        to_dst_neutral=args.solar_to_dst_neutral,
    )
    if "timestamp" not in sol5.columns or "pv_generation_kwh" not in sol5.columns:
        raise ValueError("solar_to_5min must return columns: 'timestamp', 'pv_generation_kwh'.")

    # Ensure we only compare where Jemena exists (it defines the interval grid)
    total_rows = len(jem5)
    if total_rows == 0:
        raise ValueError("No Jemena rows in the specified date window.")

    results = []

    for m in shifts:
        shifted = sol5.copy()
        shifted["timestamp"] = shifted["timestamp"] + pd.Timedelta(minutes=m)

        df = jem5.merge(shifted, on="timestamp", how="left")
        df["pv_generation_kwh"] = df["pv_generation_kwh"].fillna(0.0)

        pv_lt_export = int((df["pv_generation_kwh"] + 1e-9 < df["grid_export_kwh"]).sum())

        # Also report negative total load as a secondary guardrail (should be 0 in your latest 2024 run)
        load_total = df["grid_import_kwh"] + df["pv_generation_kwh"] - df["grid_export_kwh"]
        neg_load = int((load_total < -1e-6).sum())

        results.append(
            {
                "solar_shift_min": m,
                "rows": total_rows,
                "pv_lt_export_count": pv_lt_export,
                "pv_lt_export_pct": pv_lt_export / total_rows * 100.0,
                "neg_load_count": neg_load,
            }
        )

    res = pd.DataFrame(results).sort_values(["pv_lt_export_count", "neg_load_count", "solar_shift_min"]).reset_index(drop=True)

    print("\n=== Solar Shift Diagnostic (lower is better) ===")
    print(f"Window: [{start} .. {end})  Rows: {total_rows}")
    print(res.to_string(index=False))

    best = res.iloc[0]
    print("\nBest candidate shift:")
    print(
        f"  solar_shift_min={int(best['solar_shift_min'])}  "
        f"pv_lt_export={int(best['pv_lt_export_count'])} ({best['pv_lt_export_pct']:.2f}%)  "
        f"neg_load={int(best['neg_load_count'])}"
    )

    print("\nInterpretation:")
    print("  - If one shift materially reduces PV<export versus others, apply that shift permanently to solar timestamps.")
    print("  - If shifts barely change the score, the issue is not a simple timestamp offset (likely mapping/interval definition).")


if __name__ == "__main__":
    main()
