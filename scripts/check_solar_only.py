import pandas as pd
import numpy as np

from battery_model.data.solar import load_solar_to_5min

SOLAR_PATH = r"C:\dev\battery-tool\data\Solar_data.csv"

def main():
    df, diag = load_solar_to_5min(
        SOLAR_PATH,
        # IMPORTANT: for true 5-minute exports, you typically want this False
        shift_to_interval_end=False,
        to_dst_neutral=True,
    )

    print("Diagnostics:", diag)
    print("Rows:", len(df))
    print("Start:", df["timestamp"].min())
    print("End:", df["timestamp"].max())

    # 1) Basic invariants
    assert df["timestamp"].is_monotonic_increasing, "Timestamps not monotonic"
    assert df["timestamp"].is_unique, "Duplicate timestamps exist"
    assert (df["pv_generation_kwh"] >= -1e-9).all(), "Negative PV kWh detected"

    # 2) Check 5-minute grid
    deltas = df["timestamp"].diff().dropna()
    # Allow gaps (missing intervals), but the *mode* should be 5 minutes
    mode_minutes = int(round(deltas.mode().iloc[0].total_seconds() / 60))
    print("Most common delta (minutes):", mode_minutes)
    assert mode_minutes == 5, f"Expected 5-minute cadence; got mode {mode_minutes} minutes"

    # 3) Per-day completeness
    df["date"] = df["timestamp"].dt.date
    counts = df.groupby("date").size()
    print("Days:", counts.shape[0])
    print("Min intervals/day:", counts.min(), "Max intervals/day:", counts.max())
    bad_days = counts[(counts != 288)]
    if not bad_days.empty:
        print("\nDays with != 288 intervals (need investigation):")
        print(bad_days.head(30))

    # 4) Missing interval detection (global)
    full_index = pd.date_range(df["timestamp"].min(), df["timestamp"].max(), freq="5min")
    missing = full_index.difference(df["timestamp"])
    print("\nMissing 5-min intervals total:", len(missing))
    if len(missing) > 0:
        # show a few clusters
        miss_s = pd.Series(missing)
        gaps = miss_s.diff().dt.total_seconds().div(60).fillna(5)
        # points where the missing sequence breaks
        breaks = np.where(gaps.values != 5)[0]
        print("Example missing intervals:")
        print(miss_s.head(20))

    # 5) PV shape sanity: daily totals distribution
    daily_kwh = df.groupby("date")["pv_generation_kwh"].sum()
    print("\nDaily PV kWh summary:")
    print(daily_kwh.describe(percentiles=[0.01, 0.05, 0.5, 0.95, 0.99]))

    # Flag absurd days (tune thresholds once you know system size)
    suspicious = daily_kwh[(daily_kwh < 0) | (daily_kwh > 200)]
    if not suspicious.empty:
        print("\nSuspicious daily totals (check system size / units):")
        print(suspicious.head(30))

    print("\nSolar-only checks completed.")

if __name__ == "__main__":
    main()
