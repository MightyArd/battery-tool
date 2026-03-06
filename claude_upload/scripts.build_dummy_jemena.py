import pandas as pd
import numpy as np

import os
from datetime import datetime

from battery_model.data.solar import solar_to_5min

# ============================================================
# CONFIG (AUTHORITATIVE PATHS)
# ============================================================

SOLAR_PATH = r"C:\dev\battery-tool\data\Solar_data.csv"
JEMENA_REAL_PATH = r"C:\dev\battery-tool\data\jemena_2025_10_17_to_2025_12_27.csv"
OUT_PATH = r"C:\dev\battery-tool\data\jemena_dummy_2022_01_01_to_2025_12_27_5min.csv"

# Ignore unreliable early solar
SOLAR_MIN_TIMESTAMP = pd.Timestamp("2020-12-25 00:00:00")

# ============================================================
# HARD ASSERT: SOLAR FILE IDENTITY
# ============================================================

if not os.path.isfile(SOLAR_PATH):
    raise FileNotFoundError(
        f"SOLAR FILE NOT FOUND:\n{SOLAR_PATH}\n"
        "Check the path and ensure the file exists."
    )

stat = os.stat(SOLAR_PATH)
print("[build_dummy_jemena] USING SOLAR FILE:")
print(f"[build_dummy_jemena]   Path: {SOLAR_PATH}")
print(f"[build_dummy_jemena]   Size: {stat.st_size / 1024:.1f} KB")
print(
    f"[build_dummy_jemena]   Modified: "
    f"{datetime.fromtimestamp(stat.st_mtime)}"
)

JEMENA_REAL_PATH = r"C:\dev\battery-tool\data\jemena_2025_10_17_to_2025_12_27.csv"
OUT_PATH = r"C:\dev\battery-tool\data\jemena_dummy_2022_01_01_to_2025_12_27_5min.csv"

# Ignore unreliable early solar
SOLAR_MIN_TIMESTAMP = pd.Timestamp("2020-12-25 00:00:00")

HALF_HOUR_COLS = [
    "00:00 - 00:30", "00:30 - 01:00", "01:00 - 01:30", "01:30 - 02:00",
    "02:00 - 02:30", "02:30 - 03:00", "03:00 - 03:30", "03:30 - 04:00",
    "04:00 - 04:30", "04:30 - 05:00", "05:00 - 05:30", "05:30 - 06:00",
    "06:00 - 06:30", "06:30 - 07:00", "07:00 - 07:30", "07:30 - 08:00",
    "08:00 - 08:30", "08:30 - 09:00", "09:00 - 09:30", "09:30 - 10:00",
    "10:00 - 10:30", "10:30 - 11:00", "11:00 - 11:30", "11:30 - 12:00",
    "12:00 - 12:30", "12:30 - 13:00", "13:00 - 13:30", "13:30 - 14:00",
    "14:00 - 14:30", "14:30 - 15:00", "15:00 - 15:30", "15:30 - 16:00",
    "16:00 - 16:30", "16:30 - 17:00", "17:00 - 17:30", "17:30 - 18:00",
    "18:00 - 18:30", "18:30 - 19:00", "19:00 - 19:30", "19:30 - 20:00",
    "20:00 - 20:30", "20:30 - 21:00", "21:00 - 21:30", "21:30 - 22:00",
    "22:00 - 22:30", "22:30 - 23:00", "23:00 - 23:30", "23:30 - 00:00",
]

# ============================================================
# LOGGING
# ============================================================

def log(msg: str) -> None:
    print(f"[build_dummy_jemena] {msg}")

# ============================================================
# JEMENA INGESTION
# ============================================================

def _end_time_from_col(col: str) -> str:
    return col.split("-")[1].strip()

def _jemena_to_5min_long(path: str) -> pd.DataFrame:
    raw = pd.read_csv(path)

    log(f"Loaded Jemena rows: {len(raw)}")
    log(f"CON/GEN counts:\n{raw['CON/GEN'].value_counts()}")

    long = raw.melt(
        id_vars=["CON/GEN", "DATE"],
        value_vars=HALF_HOUR_COLS,
        var_name="hh",
        value_name="kwh_30m",
    )

    long["kwh_30m"] = pd.to_numeric(long["kwh_30m"], errors="coerce").fillna(0.0)
    long["date"] = pd.to_datetime(long["DATE"], dayfirst=True).dt.date
    long["end"] = long["hh"].map(_end_time_from_col)

    long["ts_30m_end"] = pd.to_datetime(long["date"].astype(str) + " " + long["end"])

    offsets = pd.to_timedelta([25, 20, 15, 10, 5, 0], unit="m")
    expanded = []

    for off in offsets:
        tmp = long[["CON/GEN", "ts_30m_end", "kwh_30m"]].copy()
        tmp["timestamp"] = tmp["ts_30m_end"] - off
        tmp["kwh_5m"] = tmp["kwh_30m"] / 6.0
        expanded.append(tmp[["CON/GEN", "timestamp", "kwh_5m"]])

    df = pd.concat(expanded, ignore_index=True)

    piv = df.pivot_table(
        index="timestamp",
        columns="CON/GEN",
        values="kwh_5m",
        aggfunc="sum",
        fill_value=0.0,
    ).reset_index()

    piv = piv.rename(columns={
        "Consumption": "grid_import_kwh",
        "Generation": "grid_export_kwh",
    })

    piv["grid_import_kwh"] = piv.get("grid_import_kwh", 0.0)
    piv["grid_export_kwh"] = piv.get("grid_export_kwh", 0.0)

    piv = piv.sort_values("timestamp")

    log(f"Expanded Jemena to 5-minute rows: {len(piv)}")
    log(f"Jemena window: {piv['timestamp'].min()} → {piv['timestamp'].max()}")

    return piv[["timestamp", "grid_import_kwh", "grid_export_kwh"]]

# ============================================================
# LOAD SHAPE + SEASONALITY
# ============================================================

def _add_keys(df: pd.DataFrame) -> pd.DataFrame:
    t = df["timestamp"]
    df["interval_idx"] = ((t.dt.hour * 60 + t.dt.minute) // 5).astype(int)
    df["dow"] = t.dt.dayofweek
    df["month"] = t.dt.month
    return df

def _cap_ev_spikes(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby(["dow", "interval_idx"])["load_kwh"]
    med = g.median()
    mad = g.apply(lambda s: np.median(np.abs(s - np.median(s)))) + 1e-6

    df = df.join(med.rename("med"), on=["dow", "interval_idx"])
    df = df.join(mad.rename("mad"), on=["dow", "interval_idx"])
    df["load_kwh_capped"] = np.minimum(df["load_kwh"], df["med"] + 3 * df["mad"])
    return df

def _default_season_curve():
    return {
        1: 0.95, 2: 0.92, 3: 0.95, 4: 1.00,
        5: 1.06, 6: 1.12, 7: 1.15, 8: 1.12,
        9: 1.06, 10: 1.00, 11: 0.97, 12: 0.98,
    }

# ============================================================
# MAIN
# ============================================================

def main():
    # ------------------ Solar ------------------
    log("Loading solar data...")
    solar = solar_to_5min(SOLAR_PATH, shift_to_interval_end=False)

    if "pv_generation_kwh" not in solar.columns:
        raise ValueError("Solar loader did not return pv_generation_kwh. Check solar.py output schema.")

    solar["pv_generation_kwh"] = pd.to_numeric(solar["pv_generation_kwh"], errors="coerce").fillna(0.0)
    solar = solar.sort_values("timestamp")

    log(f"Solar raw rows: {len(solar)}")
    if len(solar) > 0:
        log(f"Solar raw window: {solar['timestamp'].min()} → {solar['timestamp'].max()}")

    # Heuristic to catch the example/sample file case
    if len(solar) == 288:
        log("WARNING: Solar dataset is exactly 288 rows (1 day). This looks like a sample export, not the full history.")

    before = len(solar)
    solar = solar.loc[solar["timestamp"] >= SOLAR_MIN_TIMESTAMP].copy()
    removed = before - len(solar)

    log(f"Ignored {removed} solar rows before {SOLAR_MIN_TIMESTAMP}")

    if solar.empty:
        raise ValueError(
            "No usable solar data after 25/12/2020. "
            "This usually means SOLAR_PATH still points to the sample 23–24 Dec 2020 export. "
            "Update SOLAR_PATH to your full solar history (2022–2025) and rerun."
        )

    log(f"Solar window (post-filter): {solar['timestamp'].min()} → {solar['timestamp'].max()}")
    log(f"Solar rows (post-filter): {len(solar)}")


    # ------------------ Jemena ------------------
    log("Loading real Jemena data...")
    jem = _jemena_to_5min_long(JEMENA_REAL_PATH)

    # ------------------ Overlap ------------------
    overlap = jem.merge(solar, on="timestamp", how="inner")
    log(f"Overlap rows (solar ∩ jemena): {len(overlap)}")

    if len(overlap) > 0:
        log("Using TRUE household load (import + solar − export)")
        overlap["load_kwh"] = (
            overlap["grid_import_kwh"]
            + overlap["pv_generation_kwh"]
            - overlap["grid_export_kwh"]
        ).clip(lower=0)

    else:
        log("⚠ NO overlap — using grid import proxy only")
        overlap = jem.copy()
        overlap["load_kwh"] = overlap["grid_import_kwh"].clip(lower=0)

    overlap = _add_keys(overlap)
    overlap = _cap_ev_spikes(overlap)

    # ------------------ Baseload shape ------------------
    shape = (
        overlap.groupby(["dow", "interval_idx"])["load_kwh_capped"]
        .median()
        .reset_index()
        .rename(columns={"load_kwh_capped": "baseload_kwh_5m"})
    )

    log(f"Baseload shape rows: {len(shape)}")

    # ------------------ Seasonal scaling ------------------
    month_totals = overlap.groupby("month")["load_kwh_capped"].sum()
    base = month_totals.mean()
    observed = (month_totals / base).to_dict()

    defaults = _default_season_curve()
    anchor = observed.get(10, defaults[10]) / defaults[10]

    month_mult = {
        m: observed.get(m, defaults[m] * anchor)
        for m in range(1, 13)
    }

    log(f"Monthly multipliers: {month_mult}")

    # ------------------ Apply to full solar ------------------
    full = _add_keys(solar.copy())
    full = full.merge(shape, on=["dow", "interval_idx"], how="left")

    full["baseload_kwh_5m"] = full["baseload_kwh_5m"].fillna(shape["baseload_kwh_5m"].median())
    full["load_non_ev_kwh"] = full["baseload_kwh_5m"] * full["month"].map(month_mult)

    full["grid_export_kwh"] = (full["pv_generation_kwh"] - full["load_non_ev_kwh"]).clip(lower=0)
    full["grid_import_kwh"] = (full["load_non_ev_kwh"] - full["pv_generation_kwh"]).clip(lower=0)

    # ------------------ Invariants ------------------
    assert (full["grid_import_kwh"] >= 0).all()
    assert (full["grid_export_kwh"] >= 0).all()
    assert (full["pv_generation_kwh"] >= full["grid_export_kwh"]).all()

    # ------------------ Output ------------------
    out = full[["timestamp", "grid_import_kwh", "grid_export_kwh"]]
    out.to_csv(OUT_PATH, index=False)

    log("SUCCESS")
    log(f"Wrote dummy Jemena file to: {OUT_PATH}")

if __name__ == "__main__":
    main()
