"""
run_historical_simulation.py
=============================
Historical battery simulation using real 2021, 2022, 2023 interval data.

Runs each calendar year independently so real load/solar variance is
preserved — no averaging artefacts from a typical year.

For each year × battery size × dispatch strategy:
  - Reconstructs household load from Jemena + Solar
  - Merges AEMO spot prices (Amber-style pass-through)
  - Simulates battery operation interval-by-interval
  - Computes financial outcome vs no-battery baseline

Usage (from project root, venv active):
    python scripts\\run_historical_simulation.py

Override paths via environment variables:
    set JEMENA_IMPORT_CSV=data\\Jemena_import.csv
    set JEMENA_EXPORT_CSV=data\\Jemena_export.csv
    set SOLAR_CSV=data\\Solar_data.csv
    set PRICES_PARQUET=data\\prices_vic1_trading_20200101_20251130.parquet
    set OUT_DIR=data
"""

from __future__ import annotations

import os
import re
import sys
import warnings
from dataclasses import dataclass
from datetime import date, timedelta
from typing import List

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

JEMENA_IMPORT_CSV = os.environ.get("JEMENA_IMPORT_CSV", r"data\Jemena_import.csv")
JEMENA_EXPORT_CSV = os.environ.get("JEMENA_EXPORT_CSV", r"data\Jemena_export.csv")
SOLAR_CSV         = os.environ.get("SOLAR_CSV",          r"data\Solar_data.csv")
PRICES_PARQUET    = os.environ.get("PRICES_PARQUET",     r"data\prices_vic1_trading_20200101_20251130.parquet")
OUT_DIR           = os.environ.get("OUT_DIR",            r"data")

SIMULATION_YEARS  = [2021, 2022, 2023]

# Amber-style pricing
# Import = spot ($/kWh) + fixed network/retail component
# Export = spot ($/kWh), floored at 0
NETWORK_CHARGE_PER_KWH = 0.15   # $/kWh — adjust to match your actual Amber plan
EXPORT_FLOOR_KWH       = 0.00   # min export payment (0 = can be zero, never negative)

# Solar inverter DST assumption
DST_CHANGEOVER_HOUR = 4

# ---------------------------------------------------------------------------
# Battery hardware configurations
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class BatteryConfig:
    name: str
    capacity_kwh: float
    max_power_kw: float
    charge_eff: float
    discharge_eff: float
    min_soc_frac: float
    installed_cost_aud: float


BATTERY_CONFIGS: List[BatteryConfig] = [
    BatteryConfig("5 kWh",    5.0,  3.5, 0.95, 0.95, 0.10,  6_000),
    BatteryConfig("10 kWh",  10.0,  5.0, 0.95, 0.95, 0.10, 10_000),
    BatteryConfig("13.5 kWh",13.5,  5.0, 0.95, 0.95, 0.10, 13_500),
    BatteryConfig("15 kWh",  15.0,  5.0, 0.95, 0.95, 0.10, 15_000),
]

# ---------------------------------------------------------------------------
# Dispatch strategies
# ---------------------------------------------------------------------------

class SelfConsumptionStrategy:
    """
    Maximise self-consumption of solar.
    - Surplus PV charges battery.
    - Battery discharges to cover load before grid import.
    - Never charges from grid.
    """
    name = "Self-consumption"

    def decide_charge_kw(self, *, net_load_kw, soc_kwh, cfg, spot_price_kwh, interval_h):
        min_soc  = cfg.capacity_kwh * cfg.min_soc_frac
        headroom = cfg.capacity_kwh - soc_kwh
        deficit  = soc_kwh - min_soc

        if net_load_kw < 0:
            # Surplus PV → charge
            surplus_kw  = -net_load_kw
            max_charge  = min(cfg.max_power_kw, surplus_kw,
                              headroom / (cfg.charge_eff * interval_h + 1e-12))
            return max(0.0, max_charge)
        else:
            # Deficit → discharge
            max_discharge = min(cfg.max_power_kw, net_load_kw,
                                deficit * cfg.discharge_eff / (interval_h + 1e-12))
            return -max(0.0, max_discharge)


class SpotArbitrageStrategy:
    """
    Spot price arbitrage with opportunistic solar charging.
    - Always charges from surplus PV.
    - Charges from grid when spot < charge_threshold ($/kWh).
    - Discharges when spot > discharge_threshold ($/kWh).
    """
    name = "Spot arbitrage"
    charge_threshold_kwh   = 0.05   # charge when spot < $50/MWh
    discharge_threshold_kwh = 0.15  # discharge when spot > $150/MWh

    def decide_charge_kw(self, *, net_load_kw, soc_kwh, cfg, spot_price_kwh, interval_h):
        min_soc  = cfg.capacity_kwh * cfg.min_soc_frac
        headroom = cfg.capacity_kwh - soc_kwh
        deficit  = soc_kwh - min_soc

        if net_load_kw < 0:
            # Surplus PV: always charge
            surplus_kw = -net_load_kw
            max_charge = min(cfg.max_power_kw, surplus_kw,
                             headroom / (cfg.charge_eff * interval_h + 1e-12))
            return max(0.0, max_charge)

        if spot_price_kwh < self.charge_threshold_kwh and headroom > 1e-6:
            max_charge = min(cfg.max_power_kw,
                             headroom / (cfg.charge_eff * interval_h + 1e-12))
            return max(0.0, max_charge)

        if spot_price_kwh > self.discharge_threshold_kwh and deficit > 1e-6:
            max_discharge = min(cfg.max_power_kw, net_load_kw,
                                deficit * cfg.discharge_eff / (interval_h + 1e-12))
            return -max(0.0, max_discharge)

        return 0.0


STRATEGIES = [SelfConsumptionStrategy(), SpotArbitrageStrategy()]

# ---------------------------------------------------------------------------
# Battery simulation
# ---------------------------------------------------------------------------

def simulate_battery(df: pd.DataFrame, cfg: BatteryConfig, strategy) -> pd.DataFrame:
    """
    Simulate battery dispatch over a full year of 30-min intervals.

    Input df columns: household_load_kwh, pv_generation_kwh,
                      import_price_kwh, export_price_kwh

    Adds columns: batt_charge_kwh, batt_discharge_kwh, soc_kwh,
                  grid_import_kwh, grid_export_kwh
    """
    interval_h = 0.5
    n          = len(df)

    load  = df["household_load_kwh"].values
    pv    = df["pv_generation_kwh"].values
    imp_p = df["import_price_kwh"].values

    soc            = np.zeros(n + 1)
    soc[0]         = cfg.capacity_kwh * cfg.min_soc_frac
    batt_charge    = np.zeros(n)
    batt_discharge = np.zeros(n)
    grid_import    = np.zeros(n)
    grid_export    = np.zeros(n)

    min_soc = cfg.capacity_kwh * cfg.min_soc_frac

    for i in range(n):
        net_load_kw = (load[i] - pv[i]) / interval_h

        # Spot price = import price minus fixed network charge
        spot = imp_p[i] - NETWORK_CHARGE_PER_KWH

        desired_kw = strategy.decide_charge_kw(
            net_load_kw    = net_load_kw,
            soc_kwh        = soc[i],
            cfg            = cfg,
            spot_price_kwh = spot,
            interval_h     = interval_h,
        )

        if desired_kw >= 0:
            # Charging: energy at wall → energy in battery
            energy_in_wall = desired_kw * interval_h
            energy_in_batt = energy_in_wall * cfg.charge_eff
            # Clamp to headroom
            energy_in_batt = min(energy_in_batt, cfg.capacity_kwh - soc[i])
            energy_in_wall = energy_in_batt / cfg.charge_eff if energy_in_batt > 0 else 0.0
            batt_charge[i] = energy_in_batt
            soc[i + 1]     = soc[i] + energy_in_batt
        else:
            # Discharging: energy from battery → energy at wall
            energy_out_batt = abs(desired_kw) * interval_h
            # Clamp to available above minimum
            energy_out_batt = min(energy_out_batt, soc[i] - min_soc)
            energy_out_wall = energy_out_batt * cfg.discharge_eff
            batt_discharge[i] = energy_out_wall
            soc[i + 1]        = soc[i] - energy_out_batt

        soc[i + 1] = np.clip(soc[i + 1], min_soc, cfg.capacity_kwh)

        # Compute net grid flows for the interval
        # Priority: PV → load, then PV → battery, then battery → load
        pv_to_load    = min(pv[i], load[i])
        pv_surplus    = pv[i] - pv_to_load
        load_residual = load[i] - pv_to_load

        energy_in_wall_this = energy_in_wall if desired_kw >= 0 else 0.0
        pv_to_batt   = min(pv_surplus, energy_in_wall_this)
        grid_to_batt = max(0.0, energy_in_wall_this - pv_to_batt)
        pv_to_export = pv_surplus - pv_to_batt

        batt_to_load   = min(batt_discharge[i], load_residual) if desired_kw < 0 else 0.0
        batt_to_export = max(0.0, batt_discharge[i] - batt_to_load) if desired_kw < 0 else 0.0
        load_from_grid = max(0.0, load_residual - batt_to_load)

        grid_import[i] = load_from_grid + grid_to_batt
        grid_export[i] = pv_to_export + batt_to_export

    result = df.copy()
    result["batt_charge_kwh"]    = batt_charge
    result["batt_discharge_kwh"] = batt_discharge
    result["soc_kwh"]            = soc[:-1]
    result["grid_import_kwh"]    = grid_import
    result["grid_export_kwh"]    = grid_export
    return result

# ---------------------------------------------------------------------------
# Financial evaluation
# ---------------------------------------------------------------------------

@dataclass
class AnnualResult:
    year: int
    strategy: str
    battery: str
    capacity_kwh: float
    installed_cost_aud: float
    baseline_import_kwh: float
    baseline_export_kwh: float
    batt_import_kwh: float
    batt_export_kwh: float
    solar_kwh: float
    load_kwh: float
    cycles: float
    baseline_cost_aud: float
    battery_cost_aud: float
    annual_saving_aud: float
    simple_payback_years: float

    @property
    def self_sufficiency_pct(self):
        return 100.0 * (1.0 - self.batt_import_kwh / max(self.load_kwh, 1e-9))

    @property
    def self_consumption_pct(self):
        return 100.0 * (1.0 - self.batt_export_kwh / max(self.solar_kwh, 1e-9))


def evaluate(df_base, df_batt, cfg, strategy, year) -> AnnualResult:
    def net_cost(df):
        return (
            (df["grid_import_kwh"] * df["import_price_kwh"]).sum()
            - (df["grid_export_kwh"] * df["export_price_kwh"]).sum()
        )

    baseline_cost = net_cost(df_base)
    battery_cost  = net_cost(df_batt)
    saving = baseline_cost - battery_cost
    cycles = df_batt["batt_discharge_kwh"].sum() / cfg.capacity_kwh
    payback = cfg.installed_cost_aud / saving if saving > 1.0 else float("inf")

    return AnnualResult(
        year                = year,
        strategy            = strategy.name,
        battery             = cfg.name,
        capacity_kwh        = cfg.capacity_kwh,
        installed_cost_aud  = cfg.installed_cost_aud,
        baseline_import_kwh = df_base["grid_import_kwh"].sum(),
        baseline_export_kwh = df_base["grid_export_kwh"].sum(),
        batt_import_kwh     = df_batt["grid_import_kwh"].sum(),
        batt_export_kwh     = df_batt["grid_export_kwh"].sum(),
        solar_kwh           = df_batt["pv_generation_kwh"].sum(),
        load_kwh            = df_batt["household_load_kwh"].sum(),
        cycles              = cycles,
        baseline_cost_aud   = baseline_cost,
        battery_cost_aud    = battery_cost,
        annual_saving_aud   = saving,
        simple_payback_years= payback,
    )

# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

_START_COL_RE = re.compile(r"^\d{1,2}:\d{2}$")


def _first_sunday(year: int, month: int) -> date:
    d = date(year, month, 1)
    return d + timedelta(days=(6 - d.weekday()) % 7)


def _is_in_dst(ts: pd.Series) -> pd.Series:
    t = pd.to_datetime(ts)
    ssy = t.dt.year.where(t.dt.month >= 10, t.dt.year - 1)
    start_day = ssy.map(lambda y: _first_sunday(y, 10))
    end_day   = (ssy + 1).map(lambda y: _first_sunday(y, 4))
    d, hr = t.dt.date, t.dt.hour
    return ((d > start_day) & (d < end_day)) | \
           ((d == start_day) & (hr >= DST_CHANGEOVER_HOUR)) | \
           ((d == end_day)   & (hr <  DST_CHANGEOVER_HOUR))


def _to_aest(ts: pd.Series) -> pd.Series:
    return pd.to_datetime(ts) - pd.to_timedelta(_is_in_dst(ts).astype(int), unit="h")


def _parse_jemena_dates(raw: pd.Series, source: str) -> pd.Series:
    raw    = raw.astype(str).str.strip()
    parsed = pd.to_datetime(raw, format="%Y%m%d", errors="coerce")
    if parsed.isna().any():
        fallback = pd.to_datetime(raw, format="mixed", dayfirst=True, errors="coerce")
        recovered = int(fallback[parsed.isna()].notna().sum())
        if recovered:
            print(f"  [jemena] {parsed.isna().sum()} non-YYYYMMDD dates in "
                  f"{os.path.basename(source)} — recovered {recovered} via mixed parser.")
        parsed = parsed.fillna(fallback)
    corrupt = parsed.isna().sum()
    if corrupt:
        print(f"  [jemena] WARNING: {corrupt} corrupt Date(s) in "
              f"{os.path.basename(source)} — dropping: {raw[parsed.isna()].tolist()}")
    return parsed


def load_jemena_30min(import_csv: str, export_csv: str) -> pd.DataFrame:
    def _load(path, col):
        df = pd.read_csv(path)
        df.columns = [c.strip() for c in df.columns]
        st_cols = [c for c in df.columns if _START_COL_RE.match(c)]
        assert len(st_cols) == 48, f"Expected 48 interval cols in {path}"
        df["Date"] = _parse_jemena_dates(df["Date"], path)
        df = df.dropna(subset=["Date"])
        long = df.melt(id_vars=["Date"], value_vars=st_cols,
                       var_name="start_time", value_name="kwh")
        long["kwh"] = pd.to_numeric(long["kwh"], errors="coerce").fillna(0.0)
        long["timestamp"] = pd.to_datetime(
            long["Date"].dt.strftime("%Y-%m-%d") + " " + long["start_time"],
            format="%Y-%m-%d %H:%M", errors="coerce"
        ) + pd.Timedelta(minutes=30)
        return long[["timestamp", "kwh"]].rename(columns={"kwh": col})

    imp = _load(import_csv, "grid_import_kwh")
    exp = _load(export_csv, "grid_export_kwh")
    df  = imp.merge(exp, on="timestamp", how="outer").fillna(0.0)
    return df.sort_values("timestamp").drop_duplicates("timestamp").reset_index(drop=True)


def load_solar_30min(solar_csv: str) -> pd.DataFrame:
    df = pd.read_csv(solar_csv)
    power_col = next((c for c in df.columns if "total active power" in c.lower()), None)
    if power_col is None:
        raise ValueError(f"No 'Total active power' column in {solar_csv}")
    ts_raw = pd.to_datetime(df["Time"], dayfirst=True, errors="coerce", format="mixed")
    df     = df[ts_raw.notna()].copy().reset_index(drop=True)
    ts_raw = ts_raw[ts_raw.notna()].reset_index(drop=True)
    df["pv_kwh_5min"] = pd.to_numeric(df[power_col], errors="coerce").fillna(0.0) * (5.0 / 60.0)
    df["ts_aest"]     = _to_aest(ts_raw)
    df["bucket"]      = df["ts_aest"].dt.floor("30min") + pd.Timedelta(minutes=30)
    agg = df.groupby("bucket", as_index=False)["pv_kwh_5min"].sum()
    return agg.rename(columns={"bucket": "timestamp", "pv_kwh_5min": "pv_generation_kwh"})


def build_interval_truth(import_csv, export_csv, solar_csv, year) -> pd.DataFrame:
    start = pd.Timestamp(f"{year}-01-01")
    end   = pd.Timestamp(f"{year+1}-01-01")

    jem = load_jemena_30min(import_csv, export_csv)
    sol = load_solar_30min(solar_csv)

    df = jem.merge(sol, on="timestamp", how="left")
    df["pv_generation_kwh"] = df["pv_generation_kwh"].fillna(0.0)
    df = df[(df["timestamp"] >= start) & (df["timestamp"] < end)].copy()

    expected = 17_520  # 365 * 48 in AEST (DST-neutral)
    if len(df) != expected:
        print(f"  [truth {year}] WARNING: expected {expected} intervals, got {len(df)}")

    df["household_load_kwh"] = (
        df["grid_import_kwh"] + df["pv_generation_kwh"] - df["grid_export_kwh"]
    ).clip(lower=0.0)

    return df.sort_values("timestamp").reset_index(drop=True)


def load_prices(path: str) -> pd.DataFrame:
    """
    Load AEMO spot prices from parquet or CSV. Returns 30-min $/kWh series.

    Parquet: expects SETTLEMENTDATE/timestamp column + RRP ($/MWh) or spot_price_kwh.
    CSV:     same column conventions, or auto-detected.
    """
    ext = os.path.splitext(path)[1].lower()

    if ext == ".parquet":
        try:
            df = pd.read_parquet(path)
        except ImportError:
            raise ImportError(
                "pyarrow is required to read parquet files.\n"
                "Install it:  pip install pyarrow\n"
                "Or convert the price file to CSV and set PRICES_PARQUET to the .csv path."
            )
    else:
        df = pd.read_csv(path)

    df.columns = [c.strip().lower() for c in df.columns]

    # Timestamp
    ts_col = next(
        (c for c in df.columns if c in ("settlementdate", "timestamp", "datetime")),
        df.columns[0]
    )
    df["timestamp"] = pd.to_datetime(df[ts_col], errors="coerce")
    df = df.dropna(subset=["timestamp"])

    # Filter to VIC1 if region column present
    for rcol in ("regionid", "region"):
        if rcol in df.columns:
            vic = df[df[rcol].str.upper().str.contains("VIC", na=False)]
            if not vic.empty:
                df = vic.copy()
            break

    # Price column — detect $/MWh vs $/kWh by magnitude
    price_col = next(
        (c for c in df.columns
         if any(k in c for k in ("rrp", "spot_price", "price"))),
        None
    )
    if price_col is None:
        raise ValueError(f"No price column found in {path}. Columns: {list(df.columns)}")

    raw_price = pd.to_numeric(df[price_col], errors="coerce").fillna(0.0)
    # If median absolute value > 5, assume $/MWh; otherwise assume $/kWh
    scale = 1 / 1000.0 if raw_price.abs().median() > 5 else 1.0
    df["spot_price_kwh"] = raw_price * scale

    df = df[["timestamp", "spot_price_kwh"]].sort_values("timestamp")

    # Resample 5-min → 30-min if needed
    freq_min = int(round(
        df["timestamp"].diff().dropna().median().total_seconds() / 60
    ))
    if freq_min < 28:   # 5-min source
        df = (
            df.set_index("timestamp")
              .resample("30min", label="right", closed="right")["spot_price_kwh"]
              .mean()
              .reset_index()
        )

    df = df.sort_values("timestamp").drop_duplicates("timestamp").reset_index(drop=True)

    p = df["spot_price_kwh"]
    print(f"  [prices] {len(df):,} 30-min intervals  "
          f"({df['timestamp'].min().date()} → {df['timestamp'].max().date()})")
    print(f"  [prices] Spot $/kWh:  mean={p.mean():.4f}  "
          f"p5={p.quantile(0.05):.4f}  p95={p.quantile(0.95):.4f}  "
          f"min={p.min():.4f}  max={p.max():.4f}")
    return df


def attach_prices(df: pd.DataFrame, prices: pd.DataFrame) -> pd.DataFrame:
    df = df.merge(prices, on="timestamp", how="left")
    missing = df["spot_price_kwh"].isna().sum()
    if missing:
        fill = df["spot_price_kwh"].mean()
        print(f"  [prices] {missing} intervals without price — filling with mean "
              f"${fill*1000:.1f}/MWh")
        df["spot_price_kwh"] = df["spot_price_kwh"].fillna(fill)
    df["import_price_kwh"] = df["spot_price_kwh"] + NETWORK_CHARGE_PER_KWH
    df["export_price_kwh"] = df["spot_price_kwh"].clip(lower=EXPORT_FLOOR_KWH)
    return df

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> int:
    print("=" * 65)
    print("  Historical Battery Simulation  —  2021 / 2022 / 2023")
    print("=" * 65)
    for label, val in [
        ("Jemena import",  JEMENA_IMPORT_CSV),
        ("Jemena export",  JEMENA_EXPORT_CSV),
        ("Solar",          SOLAR_CSV),
        ("Prices",         PRICES_PARQUET),
        ("Network charge", f"${NETWORK_CHARGE_PER_KWH:.3f}/kWh (fixed on import)"),
        ("Export",         "full spot pass-through"),
    ]:
        print(f"  {label:<16}: {val}")
    print()

    for path in [JEMENA_IMPORT_CSV, JEMENA_EXPORT_CSV, SOLAR_CSV, PRICES_PARQUET]:
        if not os.path.exists(path):
            print(f"ERROR: Missing file: {path}")
            return 1

    os.makedirs(OUT_DIR, exist_ok=True)

    print("Loading AEMO spot prices...")
    prices = load_prices(PRICES_PARQUET)
    print()

    all_results: List[AnnualResult] = []

    for year in SIMULATION_YEARS:
        print(f"{'─' * 65}")
        print(f"  Year {year}")
        print(f"{'─' * 65}")

        df = build_interval_truth(
            JEMENA_IMPORT_CSV, JEMENA_EXPORT_CSV, SOLAR_CSV, year
        )
        df = attach_prices(df, prices)

        b_cost_raw = (
            (df["grid_import_kwh"] * df["import_price_kwh"]).sum()
            - (df["grid_export_kwh"] * df["export_price_kwh"]).sum()
        )

        print(f"  Intervals    : {len(df):,}")
        print(f"  Solar        : {df['pv_generation_kwh'].sum():>8,.1f} kWh")
        print(f"  Load         : {df['household_load_kwh'].sum():>8,.1f} kWh")
        print(f"  Grid import  : {df['grid_import_kwh'].sum():>8,.1f} kWh")
        print(f"  Grid export  : {df['grid_export_kwh'].sum():>8,.1f} kWh")
        print(f"  Baseline cost: ${b_cost_raw:>8,.2f}  (no battery)")
        print(f"\n  {'Battery':<14} {'Strategy':<22} {'Saving':>10}  {'Payback':>10}  {'Cycles':>7}")
        print(f"  {'─'*14} {'─'*22} {'─'*10}  {'─'*10}  {'─'*7}")

        for cfg in BATTERY_CONFIGS:
            for strategy in STRATEGIES:
                df_sim = simulate_battery(df, cfg, strategy)
                result = evaluate(df, df_sim, cfg, strategy, year)
                all_results.append(result)

                payback_str = (
                    f"{result.simple_payback_years:.1f} yrs"
                    if result.simple_payback_years < 100 else "never"
                )
                sign = "+" if result.annual_saving_aud >= 0 else ""
                print(
                    f"  {cfg.name:<14} {strategy.name:<22} "
                    f"{sign}${result.annual_saving_aud:>8,.0f}  "
                    f"{payback_str:>10}  "
                    f"{result.cycles:>7.0f}"
                )
        print()

    # ------------------------------------------------------------------
    # Write detailed results CSV
    # ------------------------------------------------------------------
    rows = []
    for r in all_results:
        rows.append({
            "year":                  r.year,
            "strategy":              r.strategy,
            "battery":               r.battery,
            "capacity_kwh":          r.capacity_kwh,
            "installed_cost_aud":    r.installed_cost_aud,
            "solar_kwh":             round(r.solar_kwh, 1),
            "load_kwh":              round(r.load_kwh, 1),
            "baseline_import_kwh":   round(r.baseline_import_kwh, 1),
            "batt_import_kwh":       round(r.batt_import_kwh, 1),
            "baseline_export_kwh":   round(r.baseline_export_kwh, 1),
            "batt_export_kwh":       round(r.batt_export_kwh, 1),
            "baseline_cost_aud":     round(r.baseline_cost_aud, 2),
            "battery_cost_aud":      round(r.battery_cost_aud, 2),
            "annual_saving_aud":     round(r.annual_saving_aud, 2),
            "simple_payback_years":  (
                round(r.simple_payback_years, 1)
                if r.simple_payback_years < 999 else None
            ),
            "cycles":                round(r.cycles, 0),
            "self_sufficiency_pct":  round(r.self_sufficiency_pct, 1),
            "self_consumption_pct":  round(r.self_consumption_pct, 1),
        })

    results_df = pd.DataFrame(rows)
    out_path = os.path.join(OUT_DIR, "historical_simulation_results.csv")
    results_df.to_csv(out_path, index=False)

    # ------------------------------------------------------------------
    # 3-year summary
    # ------------------------------------------------------------------
    print("=" * 65)
    print("  3-YEAR AVERAGE  —  Saving & Payback")
    print("=" * 65)
    print(f"  {'Strategy':<22} {'Battery':<14} {'Avg saving':>11}  "
          f"{'Range':>18}  {'Avg payback':>12}")
    print(f"  {'─'*22} {'─'*14} {'─'*11}  {'─'*18}  {'─'*12}")

    summary_rows = []
    for strategy in STRATEGIES:
        for cfg in BATTERY_CONFIGS:
            sub = results_df[
                (results_df["strategy"] == strategy.name) &
                (results_df["battery"]  == cfg.name)
            ]
            avg_s  = sub["annual_saving_aud"].mean()
            min_s  = sub["annual_saving_aud"].min()
            max_s  = sub["annual_saving_aud"].max()
            payback = cfg.installed_cost_aud / avg_s if avg_s > 1 else float("inf")
            payback_str = f"{payback:.1f} yrs" if payback < 100 else "never"
            print(
                f"  {strategy.name:<22} {cfg.name:<14} ${avg_s:>10,.0f}  "
                f"  ${min_s:>7,.0f}–${max_s:>7,.0f}  "
                f"{payback_str:>12}"
            )
            summary_rows.append({
                "strategy":           strategy.name,
                "battery":            cfg.name,
                "capacity_kwh":       cfg.capacity_kwh,
                "installed_cost_aud": cfg.installed_cost_aud,
                "avg_saving_aud":     round(avg_s, 2),
                "min_saving_aud":     round(min_s, 2),
                "max_saving_aud":     round(max_s, 2),
                "avg_payback_years":  round(payback, 1) if payback < 999 else None,
            })
        print()

    summary_df = pd.DataFrame(summary_rows)
    summary_path = os.path.join(OUT_DIR, "historical_simulation_summary.csv")
    summary_df.to_csv(summary_path, index=False)

    print(f"Detailed results : {out_path}")
    print(f"Summary          : {summary_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
