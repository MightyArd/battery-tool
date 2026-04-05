"""
Battery Storage Simulation Tool — Streamlit App  (v3)
=====================================================
Loads household solar, grid, and EV data and runs a deterministic
interval-by-interval battery simulation across five operational
paradigms, presenting financial and operational results via
interactive Plotly charts.

Primary data path: processed Parquet files (interval_truth_5min.parquet
or typical_year_5min.parquet) produced by the pipeline scripts.
Fallback: raw CSVs (slow — requires full DST-correction pipeline).

Usage:
    streamlit run app.py
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

# ─────────────────────────────────────────────────────────────────────
# App configuration
# ─────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Battery Storage Simulator",
    page_icon="🔋",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────────────────
# Defaults
# ─────────────────────────────────────────────────────────────────────
_DEFAULT_DATA_DIR = os.environ.get(
    "BATTERY_DATA_DIR",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "data"),
)

DEFAULT_FLAT_RATE     = 0.30
DEFAULT_PEAK_RATE     = 0.48
DEFAULT_OFFPEAK_RATE  = 0.22
DEFAULT_EXPORT_RATE   = 0.05
DEFAULT_DAILY_SUPPLY  = 1.05
DEFAULT_DEGRAD_COST   = 0.12   # $/kWh throughput

SETTINGS_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".battery_settings.json")

# Keys that should survive a page reload
_PERSISTED_KEYS = [
    "data_source", "data_dir", "parquet_choice", "parquet_file",
    "solar_file", "jemena_imp_file", "jemena_exp_file", "ev_file", "hist_file",
    "capacity", "charge_rate", "discharge_rate", "grid_export_limit", "min_soc", "max_soc",
    "initial_soc", "efficiency", "degrad_cost", "installed_cost",
    "flat_rate", "export_rate", "peak_export_rate", "offpeak_export_rate", "daily_supply", "peak_rate", "offpeak_rate",
    "peak_start", "peak_end", "strategy", "vpp_events",
    "ev_enabled", "ev_daily_kwh", "ev_charge_rate_kw", "ev_window",
    "analysis_years", "discount_rate", "elec_escalation", "degradation_pa", "residual_pct",
    "use_actual_prices", "prices_file",
    "free_start", "free_end", "export_start", "export_end", "bonus_start", "bonus_end", "bonus_import_amount",
]

# ─────────────────────────────────────────────────────────────────────
# Colour palette
# ─────────────────────────────────────────────────────────────────────
COLOURS = {
    "solar":      "#F59E0B",
    "load":       "#3B82F6",
    "ev":         "#8B5CF6",
    "import":     "#EF4444",
    "export":     "#10B981",
    "soc":        "#6366F1",
    "battery":    "#06B6D4",
    "saving":     "#22C55E",
    "baseline":   "#94A3B8",
    "cumulative": "#D946EF",
    "npv":        "#F97316",
}


# ─────────────────────────────────────────────────────────────────────
# Settings persistence (survives page reload)
# ─────────────────────────────────────────────────────────────────────
import json as _json

def _load_persisted_settings() -> dict:
    """Return saved settings from disk, or empty dict if none exist."""
    try:
        with open(SETTINGS_FILE, "r") as f:
            return _json.load(f)
    except (FileNotFoundError, _json.JSONDecodeError):
        return {}

def _save_persisted_settings() -> None:
    """Write current session_state values for persisted keys to disk."""
    data = {k: st.session_state[k] for k in _PERSISTED_KEYS if k in st.session_state}
    try:
        with open(SETTINGS_FILE, "w") as f:
            _json.dump(data, f, indent=2)
    except OSError:
        pass  # non-fatal — settings just won't persist


# =====================================================================
# DATA LOADING
# =====================================================================

def _ensure_monotonic_unique(df, ts_col="timestamp"):
    df = df.copy()
    df[ts_col] = pd.to_datetime(df[ts_col], errors="coerce")
    df = df.dropna(subset=[ts_col])
    df = df.sort_values(ts_col).drop_duplicates(subset=[ts_col], keep="first")
    return df


def _expand_30min_to_5min(df_30, ts_col, energy_col):
    df = df_30[[ts_col, energy_col]].copy()
    df[ts_col] = pd.to_datetime(df[ts_col], errors="coerce")
    df = df.dropna(subset=[ts_col]).sort_values(ts_col).set_index(ts_col)
    full_index = pd.date_range(df.index.min(), df.index.max(), freq="5min")
    df5 = df.reindex(full_index).ffill()
    df5[energy_col] = df5[energy_col] / 6.0
    df5 = df5.reset_index().rename(columns={"index": ts_col})
    return df5


# --- DST neutralisation (CSV path only) ----------------------------

def _first_sunday(year, month):
    from datetime import date, timedelta
    d = date(year, month, 1)
    offset = (6 - d.weekday()) % 7
    return d + timedelta(days=offset)


def _is_in_dst_vic(ts, changeover_hour=4):
    t = pd.to_datetime(ts, errors="coerce")
    season_start_year = t.dt.year.where(t.dt.month >= 10, t.dt.year - 1)
    start_day = season_start_year.map(lambda y: _first_sunday(y, 10))
    end_day = (season_start_year + 1).map(lambda y: _first_sunday(y, 4))
    d = t.dt.date
    hr = t.dt.hour
    in_core = (d > start_day) & (d < end_day)
    on_start = (d == start_day) & (hr >= changeover_hour)
    on_end = (d == end_day) & (hr < changeover_hour)
    return in_core | on_start | on_end


def _to_dst_neutral(ts):
    t = pd.to_datetime(ts, errors="coerce")
    mask = _is_in_dst_vic(t)
    return t - pd.to_timedelta(mask.astype(int), unit="h")


# --- Jemena CSV loader (fallback path) -----------------------------

_START_TIME_RE = re.compile(r"^\d{1,2}:\d{2}$")


def _load_jemena_split_file(csv_path):
    df = pd.read_csv(csv_path)
    df.columns = [c.strip() for c in df.columns]
    start_time_cols = [c for c in df.columns if _START_TIME_RE.match(c.strip())]
    if len(start_time_cols) != 48:
        raise ValueError(
            f"Expected 48 half-hour columns in {csv_path}, found {len(start_time_cols)}")
    raw_dates = df["Date"].astype(str).str.strip()
    parsed = pd.to_datetime(raw_dates, format="%Y%m%d", errors="coerce")
    if parsed.isna().any():
        fallback = pd.to_datetime(raw_dates, format="mixed", dayfirst=True, errors="coerce")
        parsed = parsed.fillna(fallback)
    df["Date"] = parsed
    df = df.dropna(subset=["Date"])
    long = df.melt(id_vars=["Date"], value_vars=start_time_cols,
                   var_name="start_time", value_name="kwh_30min")
    long["kwh_30min"] = pd.to_numeric(long["kwh_30min"], errors="coerce").fillna(0.0)
    start_dt = pd.to_datetime(
        long["Date"].dt.strftime("%Y-%m-%d") + " " + long["start_time"],
        format="%Y-%m-%d %H:%M", errors="coerce",
    )
    long["timestamp"] = start_dt + pd.Timedelta(minutes=30)
    return long[["timestamp", "kwh_30min"]].dropna(subset=["timestamp"])


def load_jemena_30min(import_csv, export_csv):
    imp = _load_jemena_split_file(import_csv).rename(
        columns={"kwh_30min": "grid_import_kwh"})
    exp = _load_jemena_split_file(export_csv).rename(
        columns={"kwh_30min": "grid_export_kwh"})
    merged = imp.merge(exp, on="timestamp", how="outer").fillna(0.0)
    return _ensure_monotonic_unique(merged, "timestamp")[
        ["timestamp", "grid_import_kwh", "grid_export_kwh"]]


def load_solar_5min_from_csv(csv_path):
    df = pd.read_csv(csv_path)
    power_col = next(
        (c for c in df.columns if "active power" in c.lower() and "(kw" in c.lower()),
        next((c for c in df.columns if c != "Time" and "(kw" in c.lower()), None)
    )
    if power_col is None:
        raise ValueError("No kW power column found in Solar CSV")
    ts = pd.to_datetime(df["Time"], dayfirst=True, errors="coerce", format="mixed")
    df = df.copy()
    df["timestamp"] = _to_dst_neutral(ts)
    df = df.dropna(subset=["timestamp"]).sort_values("timestamp")
    power_kw = pd.to_numeric(df[power_col], errors="coerce").fillna(0.0)
    df["pv_generation_kwh"] = power_kw * (5.0 / 60.0)
    return df[["timestamp", "pv_generation_kwh"]].groupby(
        "timestamp", as_index=False).sum()


def load_ev_5min_from_csv(csv_path):
    df = pd.read_csv(csv_path)
    df.columns = [c.strip() for c in df.columns]
    df["start_ts"] = pd.to_datetime(df["Start"], errors="coerce")
    df["end_ts"] = pd.to_datetime(df["End"], errors="coerce")
    df["energy_kwh"] = pd.to_numeric(df["TotalChargedkWh"], errors="coerce").fillna(0.0)
    df = df.dropna(subset=["start_ts", "end_ts"])
    df = df[df["end_ts"] > df["start_ts"]].copy()
    if df.empty:
        return pd.DataFrame(columns=["timestamp", "ev_kwh"])
    step = pd.Timedelta("5min")
    start = df["start_ts"].min().floor("5min")
    end = df["end_ts"].max().ceil("5min")
    idx = pd.date_range(start + step, end, freq="5min")
    ev = pd.DataFrame({"timestamp": idx, "ev_kwh": 0.0})
    for row in df.itertuples(index=False):
        s, e, energy = row.start_ts, row.end_ts, float(row.energy_kwh)
        if energy <= 0:
            continue
        first_end = s.floor("5min") + step
        last_end = e.ceil("5min")
        interval_ends = pd.date_range(first_end, last_end, freq="5min")
        if len(interval_ends) == 0:
            continue
        overlaps = np.array([
            max(pd.Timedelta(0), min(t, e) - max(t - step, s)).total_seconds()
            for t in interval_ends
        ], dtype=float)
        total = overlaps.sum()
        if total <= 0:
            continue
        tmp = pd.DataFrame({"timestamp": interval_ends, "alloc": energy * overlaps / total})
        ev = ev.merge(tmp, on="timestamp", how="left")
        ev["ev_kwh"] += ev["alloc"].fillna(0.0)
        ev = ev.drop(columns=["alloc"])
    return _ensure_monotonic_unique(ev, "timestamp")


# --- Canonical dataset builders ------------------------------------

def load_from_parquet(parquet_path: str) -> pd.DataFrame:
    """Load and normalise a processed parquet file (interval truth or typical year)."""
    df = pd.read_parquet(parquet_path)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.sort_values("timestamp").reset_index(drop=True)

    # Normalise column names to app-internal convention
    rename = {
        "pv_generation_kwh": "pv_kwh",
        "load_non_ev_kwh":   "non_ev_load_kwh",
        "non_ev_kwh":        "non_ev_load_kwh",
    }
    df = df.rename(columns={k: v for k, v in rename.items() if k in df.columns})

    # Ensure required columns exist
    if "pv_kwh" not in df.columns:
        df["pv_kwh"] = 0.0
    if "ev_kwh" not in df.columns:
        df["ev_kwh"] = 0.0
    if "non_ev_load_kwh" not in df.columns and "load_total_kwh" in df.columns:
        df["non_ev_load_kwh"] = df["load_total_kwh"] - df["ev_kwh"]
    if "load_total_kwh" not in df.columns:
        df["load_total_kwh"] = df.get("non_ev_load_kwh", 0.0) + df["ev_kwh"]
    if "grid_import_kwh" not in df.columns:
        df["grid_import_kwh"] = 0.0
    if "grid_export_kwh" not in df.columns:
        df["grid_export_kwh"] = 0.0

    df["non_ev_load_kwh"] = df["non_ev_load_kwh"].clip(lower=0.0)
    df["year"] = df["timestamp"].dt.year
    return df


def load_from_csvs(solar_csv, jemena_imp_csv, jemena_exp_csv, ev_csv) -> pd.DataFrame:
    """Build 5-minute canonical dataset from raw CSVs (slow path)."""
    grid30 = load_jemena_30min(jemena_imp_csv, jemena_exp_csv)
    imp5 = _expand_30min_to_5min(grid30, "timestamp", "grid_import_kwh")
    exp5 = _expand_30min_to_5min(grid30, "timestamp", "grid_export_kwh")
    grid5 = imp5.merge(exp5, on="timestamp", how="outer").fillna(0.0)

    solar5 = load_solar_5min_from_csv(solar_csv)
    ev5 = (load_ev_5min_from_csv(ev_csv) if os.path.exists(ev_csv)
           else pd.DataFrame(columns=["timestamp", "ev_kwh"]))

    df = grid5.merge(solar5, on="timestamp", how="left").merge(
        ev5, on="timestamp", how="left")
    df["pv_kwh"] = df["pv_kwh"].fillna(0.0)
    df["ev_kwh"] = df["ev_kwh"].fillna(0.0)

    df["non_ev_load_kwh"] = (
        df["grid_import_kwh"] + df["pv_kwh"] - df["grid_export_kwh"]
    ).clip(lower=0.0)
    df["load_total_kwh"] = df["non_ev_load_kwh"] + df["ev_kwh"]
    df["year"] = df["timestamp"].dt.year
    return _ensure_monotonic_unique(df, "timestamp").sort_values(
        "timestamp").reset_index(drop=True)


def load_historical_results(path):
    if os.path.exists(path):
        return pd.read_csv(path)
    return pd.DataFrame()


# =====================================================================
# CONFIGURATION DATACLASSES
# =====================================================================

@dataclass
class BatteryConfig:
    capacity_kwh: float = 10.0
    min_soc_pct: float = 10.0
    max_soc_pct: float = 100.0
    initial_soc_pct: float = 10.0
    charge_rate_kw: float = 5.0
    discharge_rate_kw: float = 5.0
    grid_export_limit_kw: float = 5.0
    round_trip_efficiency: float = 0.90
    installed_cost_aud: float = 10000.0
    degradation_cost_per_kwh: float = DEFAULT_DEGRAD_COST
    rated_cycles: int = 6000
    fixed_om_pct_capital: float = 0.025

    @property
    def min_soc_kwh(self): return self.capacity_kwh * self.min_soc_pct / 100.0
    @property
    def max_soc_kwh(self): return self.capacity_kwh * self.max_soc_pct / 100.0
    @property
    def initial_soc_kwh(self): return self.capacity_kwh * self.initial_soc_pct / 100.0
    @property
    def usable_kwh(self): return self.max_soc_kwh - self.min_soc_kwh
    @property
    def one_way_efficiency(self): return self.round_trip_efficiency ** 0.5


@dataclass
class TariffConfig:
    flat_rate: float = DEFAULT_FLAT_RATE
    peak_rate: float = DEFAULT_PEAK_RATE
    offpeak_rate: float = DEFAULT_OFFPEAK_RATE
    export_rate: float = DEFAULT_EXPORT_RATE
    peak_export_rate: float = 0.15  # For ZeroHero peak export window
    offpeak_export_rate: float = DEFAULT_EXPORT_RATE
    daily_supply: float = DEFAULT_DAILY_SUPPLY
    peak_start_hour: int = 15
    peak_end_hour: int = 21
    free_start_hour: int = 11  # ZeroHero free import window start
    free_end_hour: int = 14    # ZeroHero free import window end
    export_start_hour: int = 18  # ZeroHero export window start
    export_end_hour: int = 20    # ZeroHero export window end
    bonus_start_hour: int = 18   # ZeroHero bonus non-import window start
    bonus_end_hour: int = 20     # ZeroHero bonus non-import window end
    bonus_import_amount: float = 1.0  # ZeroHero bonus amount per day for no import

    def is_peak(self, hour: int, dow: int) -> bool:
        if dow >= 5:  # weekend
            return False
        return self.peak_start_hour <= hour < self.peak_end_hour

    def export_rate_by_time(self, hour: int, dow: int) -> float:
        return self.peak_export_rate if self.is_peak(hour, dow) else self.offpeak_export_rate

    def import_rate(self, hour: int, dow: int, scenario: str) -> float:
        if scenario == "tou":
            return self.peak_rate if self.is_peak(hour, dow) else self.offpeak_rate
        if scenario == "zerohero":
            # GloBird ZeroHero: electricity is free during free window
            return 0.0 if self.free_start_hour <= hour < self.free_end_hour else self.flat_rate
        return self.flat_rate


@dataclass
class FinanceConfig:
    analysis_years: int = 15
    discount_rate_pct: float = 5.0
    electricity_escalation_pct: float = 3.0
    battery_degradation_pct_pa: float = 2.0
    residual_value_pct: float = 0.0


# =====================================================================
# SIMULATION RESULTS
# =====================================================================

@dataclass
class SimResult:
    timestamps: np.ndarray
    pv_kwh: np.ndarray
    non_ev_load_kwh: np.ndarray
    ev_kwh: np.ndarray
    load_kwh: np.ndarray
    soc_kwh: np.ndarray
    battery_charge_kwh: np.ndarray
    battery_discharge_kwh: np.ndarray
    charge_consumed_kwh: np.ndarray      # bus-side charge energy (after efficiency)
    discharge_delivered_kwh: np.ndarray  # bus-side discharge energy (after efficiency)
    grid_import_kwh: np.ndarray
    grid_export_kwh: np.ndarray
    baseline_import_kwh: np.ndarray
    baseline_export_kwh: np.ndarray
    import_price: np.ndarray
    spot_price: np.ndarray
    vpp_event: np.ndarray


@dataclass
class SimSummary:
    label: str
    strategy: str
    battery_label: str
    capacity_kwh: float
    installed_cost: float
    years: int
    total_pv_kwh: float
    total_load_kwh: float
    baseline_import_kwh: float
    baseline_export_kwh: float
    battery_import_kwh: float
    battery_export_kwh: float
    baseline_net_cost: float
    battery_net_cost: float
    bill_savings: float
    vpp_revenue: float
    fixed_om_cost: float
    replacement_cost: float
    net_annual_benefit: float
    simple_payback_years: float
    cycles: float
    self_sufficiency_pct: float
    self_consumption_pct: float
    grid_charge_pct: float
    effective_value_per_kwh: float
    # Detailed financial breakdown
    baseline_daily_charge: float
    baseline_peak_spend: float
    baseline_offpeak_spend: float
    baseline_feedin_revenue: float
    battery_daily_charge: float
    battery_peak_spend: float
    battery_offpeak_spend: float
    battery_feedin_revenue: float
    avoided_usage_cost: float

    @property
    def annual_saving(self):  # backwards compatibility
        return self.net_annual_benefit


# =====================================================================
# BATTERY DISPATCH STRATEGIES
# =====================================================================

def _passive_strategy(ctx):
    """Rule-based: charge from PV surplus, discharge to cover deficit. No optimisation."""
    pv, load, soc = ctx["pv"], ctx["load"], ctx["soc"]
    cfg, dt = ctx["cfg"], ctx["dt"]
    net = pv - load
    if net > 0:
        return min(net / dt, cfg.charge_rate_kw,
                   (cfg.max_soc_kwh - soc) / dt)
    else:
        return -min(abs(net) / dt, cfg.discharge_rate_kw,
                    max(0.0, soc - cfg.min_soc_kwh) / dt)


def _pv_buffer_strategy(ctx):
    """Self-consumption: absorb PV surplus, discharge to cover deficit. Never grid-charge."""
    pv, load, soc = ctx["pv"], ctx["load"], ctx["soc"]
    cfg, dt = ctx["cfg"], ctx["dt"]
    net = pv - load
    if net > 0:
        return min(net / dt, cfg.charge_rate_kw,
                   (cfg.max_soc_kwh - soc) / dt)
    else:
        return -min(abs(net) / dt, cfg.discharge_rate_kw,
                    max(0.0, soc - cfg.min_soc_kwh) / dt)
    # Note: Passive and PV Buffer have identical battery logic — the
    # distinction is in how EV load is scheduled (FixedTiming vs SolarAligned).
    # In the app the EV schedule is static, so the battery behaviour is
    # identical. run_scenarios.py uses the full EV scheduler hierarchy.


def _tou_strategy(ctx):
    """ToU optimiser: charge off-peak (grid), discharge peak. Never use spot prices."""
    pv, load, soc = ctx["pv"], ctx["load"], ctx["soc"]
    cfg, dt, tariff = ctx["cfg"], ctx["dt"], ctx["tariff"]
    hour, dow = ctx["hour"], ctx["dow"]
    net = pv - load

    # Always absorb PV surplus first
    if net > 0:
        return min(net / dt, cfg.charge_rate_kw,
                   (cfg.max_soc_kwh - soc) / dt)

    # Peak: discharge to cover deficit
    if tariff.is_peak(hour, dow):
        return -min(abs(net) / dt, cfg.discharge_rate_kw,
                    max(0.0, soc - cfg.min_soc_kwh) / dt)

    # Off-peak: grid-charge if spread justifies it
    spread = tariff.peak_rate - tariff.offpeak_rate
    min_spread = 2.0 * cfg.degradation_cost_per_kwh / cfg.one_way_efficiency
    if spread >= min_spread:
        headroom_kw = (cfg.max_soc_kwh - soc) / dt
        return min(headroom_kw, cfg.charge_rate_kw)

    return 0.0


def _wholesale_strategy(ctx):
    """Wholesale arbitrage: charge cheap intervals, discharge expensive. Uses spot price."""
    pv, load, soc = ctx["pv"], ctx["load"], ctx["soc"]
    cfg, dt = ctx["cfg"], ctx["dt"]
    spot = ctx.get("spot", float("nan"))
    plan_charge = ctx.get("plan_charge", False)
    plan_discharge = ctx.get("plan_discharge", False)
    net = pv - load

    if net > 0:
        if plan_charge:
            return min(cfg.charge_rate_kw, (cfg.max_soc_kwh - soc) / dt)
        return min(net / dt, cfg.charge_rate_kw, (cfg.max_soc_kwh - soc) / dt)

    if plan_discharge:
        return -min(cfg.discharge_rate_kw, max(0.0, soc - cfg.min_soc_kwh) / dt)

    if plan_charge:
        return min(cfg.charge_rate_kw, max(0.0, cfg.max_soc_kwh - soc) / dt)

    # Opportunistic discharge for load coverage
    return -min(abs(net) / dt, cfg.discharge_rate_kw,
                max(0.0, soc - cfg.min_soc_kwh) / dt)


def _vpp_strategy(ctx):
    """VPP: ToU base strategy with external discharge override during events."""
    if ctx.get("vpp_event", False):
        cfg, soc, dt = ctx["cfg"], ctx["soc"], ctx["dt"]
        return -min(cfg.discharge_rate_kw, max(0.0, soc - cfg.min_soc_kwh) / dt)
    if ctx.get("vpp_buffer", False):
        cfg, soc, dt = ctx["cfg"], ctx["soc"], ctx["dt"]
        return min(cfg.charge_rate_kw, max(0.0, cfg.max_soc_kwh - soc) / dt)
    return _tou_strategy(ctx)


def _zerohero_strategy(ctx):
    """Globird Energy ZeroHero: charge during free window, export during export window, discharge to serve load.
    
    Rules:
    - Absorb PV surplus preferentially (any time).
    - Charge to maximum capacity during free import window.
    - Export at maximum rate during export window.
    - Otherwise: only discharge to serve household load (do not import from grid).
    """
    pv, load, soc = ctx["pv"], ctx["load"], ctx["soc"]
    cfg, dt, tariff = ctx["cfg"], ctx["dt"], ctx["tariff"]
    hour, dow = ctx["hour"], ctx["dow"]
    net = pv - load

    # Priority 1: Charge at maximum rate during free import window.
    # Must come before PV-surplus check so the battery fills at max rate (not just
    # surplus rate), ensuring it is full before the export window.
    if tariff.free_start_hour <= hour < tariff.free_end_hour:
        headroom_kw = max(0.0, cfg.max_soc_kwh - soc) / dt
        return min(headroom_kw, cfg.charge_rate_kw)

    # Priority 2: Export at maximum rate during export window.
    if tariff.export_start_hour <= hour < tariff.export_end_hour:
        available_kw = max(0.0, soc - cfg.min_soc_kwh) / dt
        return -min(available_kw, cfg.discharge_rate_kw)

    # Priority 3: Absorb any PV surplus outside the above windows.
    if net > 0:
        return min(net / dt, cfg.charge_rate_kw,
                   max(0.0, cfg.max_soc_kwh - soc) / dt)

    # Otherwise: Discharge from battery to serve load — avoid grid import.
    if net < 0:
        needed_kw = -net / dt
        available_from_battery = max(0.0, soc - cfg.min_soc_kwh) / dt
        return -min(needed_kw, available_from_battery, cfg.discharge_rate_kw)

    return 0.0


STRATEGIES = {
    "Passive":                _passive_strategy,
    "PV Buffer":              _pv_buffer_strategy,
    "ToU Optimised":          _tou_strategy,
    "Wholesale (Amber-style)": _wholesale_strategy,
    "VPP":                    _vpp_strategy,
    "ZeroHero":               _zerohero_strategy,
}

# Map old strategy names to new names for backwards compatibility
STRATEGY_ALIAS = {
    "Self-consumption":      "PV Buffer",
    "Spot arbitrage":        "Wholesale (Amber-style)",
    "Time-of-use optimised": "ToU Optimised",
}


def _build_wholesale_day_plan(day_prices: pd.Series, cfg: BatteryConfig,
                               dt: float) -> Tuple[set, set]:
    """Identify charge and discharge intervals for a single day."""
    if day_prices.empty:
        return set(), set()

    eta = cfg.one_way_efficiency
    min_spread = (cfg.degradation_cost_per_kwh / eta) + (cfg.degradation_cost_per_kwh * eta)

    usable = cfg.usable_kwh
    n_charge = max(1, int(np.ceil(usable / (cfg.charge_rate_kw * dt))))
    n_discharge = max(1, int(np.ceil(usable / (cfg.discharge_rate_kw * dt))))

    sorted_asc = day_prices.sort_values()
    sorted_desc = day_prices.sort_values(ascending=False)
    charge_ts = set(sorted_asc.head(n_charge).index)
    discharge_ts = set(sorted_desc.head(n_discharge).index)

    avg_c = sorted_asc.head(n_charge).mean()
    avg_d = sorted_desc.head(n_discharge).mean()
    if (avg_d - avg_c) < min_spread:
        return set(), set()

    return charge_ts, discharge_ts


def _build_vpp_events(timestamps: pd.DatetimeIndex, tariff: TariffConfig,
                       events_per_year: int = 30, event_mins: int = 60,
                       buffer_mins: int = 60, seed: int = 42) -> Tuple[set, set]:
    """Generate a deterministic VPP event schedule."""
    rng = np.random.default_rng(seed)
    peak_ts = timestamps[
        pd.Series(timestamps).apply(
            lambda t: tariff.is_peak(t.hour, t.dayofweek)).values
    ]
    if len(peak_ts) == 0:
        return set(), set()

    ev_ints = event_mins // 5
    buf_ints = buffer_mins // 5
    total = ev_ints + buf_ints
    n = min(events_per_year, len(peak_ts) // total)
    blocks = np.array_split(np.arange(len(peak_ts)), n)
    starts = [rng.choice(b) for b in blocks if len(b) >= total]

    ts_lookup = {t: i for i, t in enumerate(timestamps)}
    event_set, buffer_set = set(), set()

    for idx in starts:
        t = peak_ts[idx]
        if t not in ts_lookup:
            continue
        main = ts_lookup[t]
        for i in range(max(0, main - buf_ints), main):
            buffer_set.add(timestamps[i])
        for i in range(main, min(main + ev_ints, len(timestamps))):
            event_set.add(timestamps[i])

    return event_set, buffer_set


# =====================================================================
# SIMULATION ENGINE
# =====================================================================

def run_simulation(df, battery: BatteryConfig, tariff: TariffConfig,
                   strategy_name: str = "PV Buffer",
                   years: Optional[List[int]] = None,
                   vpp_events_per_year: int = 30) -> Tuple[SimResult, SimSummary]:

    strategy_name = STRATEGY_ALIAS.get(strategy_name, strategy_name)
    strategy_func = STRATEGIES[strategy_name]

    data = df.copy()
    if years:
        data = data[data["year"].isin(years)].copy()
    data = data.sort_values("timestamp").reset_index(drop=True)

    n = len(data)
    # Auto-detect interval length from data
    diffs = pd.to_datetime(data["timestamp"]).diff().dropna()
    dt_minutes = max(5, int(round(diffs.median().total_seconds() / 60)))
    dt = dt_minutes / 60.0

    eta = battery.one_way_efficiency

    # Pre-build wholesale day plans if needed
    is_wholesale = strategy_name == "Wholesale (Amber-style)"
    charge_set: set = set()
    discharge_set: set = set()
    current_plan_date = None

    # Pre-build VPP event schedule
    is_vpp = strategy_name == "VPP"
    vpp_event_ts: set = set()
    vpp_buffer_ts: set = set()
    if is_vpp:
        all_ts = pd.DatetimeIndex(pd.to_datetime(data["timestamp"]))
        vpp_event_ts, vpp_buffer_ts = _build_vpp_events(
            all_ts, tariff, vpp_events_per_year)

    # Spot price series (for wholesale)
    has_spot = "spot_price_kwh" in data.columns
    spot_series = (data.set_index("timestamp")["spot_price_kwh"]
                   if has_spot else pd.Series(dtype=float))

    # Allocate output arrays
    soc_arr = np.zeros(n)
    batt_charge = np.zeros(n)
    batt_discharge = np.zeros(n)
    charge_consumed = np.zeros(n)
    discharge_delivered = np.zeros(n)
    grid_import = np.zeros(n)
    grid_export = np.zeros(n)
    import_price_arr = np.zeros(n)
    export_price_arr = np.zeros(n)
    spot_arr = np.full(n, float("nan"))
    vpp_ev_arr = np.zeros(n, dtype=bool)

    current_soc = np.clip(battery.initial_soc_kwh,
                          battery.min_soc_kwh, battery.max_soc_kwh)

    pv_vals   = data["pv_kwh"].values
    ev_vals   = data["ev_kwh"].values
    nev_vals  = data["non_ev_load_kwh"].values
    load_vals = data["load_total_kwh"].values
    ts_vals   = pd.to_datetime(data["timestamp"]).values
    hour_vals = data["timestamp"].dt.hour.values
    dow_vals  = data["timestamp"].dt.dayofweek.values
    ts_index  = pd.to_datetime(data["timestamp"])

    for i in range(n):
        ts = pd.Timestamp(ts_vals[i])
        pv   = float(pv_vals[i])
        load = float(load_vals[i])
        hour = int(hour_vals[i])
        dow  = int(dow_vals[i])

        # Rebuild wholesale day plan at day boundary
        if is_wholesale:
            today = ts.date()
            if today != current_plan_date:
                current_plan_date = today
                day_mask = (ts_index.dt.date == today).values
                if has_spot:
                    day_prices = spot_series.iloc[day_mask] if day_mask.any() else pd.Series(dtype=float)
                    charge_set, discharge_set = _build_wholesale_day_plan(
                        day_prices, battery, dt)
                else:
                    charge_set, discharge_set = set(), set()

        imp_price = tariff.import_rate(hour, dow,
                                        "tou" if strategy_name in ("ToU Optimised", "VPP") else
                                        "zerohero" if strategy_name == "ZeroHero" else
                                        "flat")
        spot_val = spot_series.get(ts, float("nan")) if has_spot else float("nan")
        eff_import = spot_val if is_wholesale and not np.isnan(spot_val) else imp_price
        eff_export = spot_val if is_wholesale and not np.isnan(spot_val) else tariff.offpeak_export_rate
        if strategy_name == "ZeroHero" and tariff.export_start_hour <= hour < tariff.export_end_hour:
            eff_export = tariff.peak_export_rate

        ctx = {
            "pv": pv, "load": load, "soc": current_soc,
            "cfg": battery, "dt": dt, "tariff": tariff,
            "hour": hour, "dow": dow,
            "spot": spot_val,
            "plan_charge": ts in charge_set,
            "plan_discharge": ts in discharge_set,
            "vpp_event": ts in vpp_event_ts,
            "vpp_buffer": ts in vpp_buffer_ts,
        }

        desired_kw = strategy_func(ctx)

        if desired_kw > 0:
            desired_kw = min(desired_kw, battery.charge_rate_kw,
                             max(0.0, battery.max_soc_kwh - current_soc) / dt)
            desired_kw = max(desired_kw, 0.0)
            bc = desired_kw * dt
            cc = bc / eta
            bd = 0.0
            dd = 0.0
        elif desired_kw < 0:
            desired_kw = max(desired_kw, -battery.discharge_rate_kw,
                             -max(0.0, current_soc - battery.min_soc_kwh) / dt)
            desired_kw = min(desired_kw, 0.0)
            bd = abs(desired_kw) * dt
            dd = bd * eta
            bc = 0.0
            cc = 0.0
        else:
            bc = cc = bd = dd = 0.0

        # Apply grid export cap: reduce battery discharge first, then curtail PV.
        export_limit_kwh = battery.grid_export_limit_kw * dt
        net_export_kwh = max(0.0, pv + dd - load - cc)
        if net_export_kwh > export_limit_kwh:
            excess = net_export_kwh - export_limit_kwh
            reduce_dd = min(dd, excess)
            dd = max(0.0, dd - reduce_dd)
            bd = dd / eta if dd > 1e-9 else 0.0

        batt_charge[i] = bc
        batt_discharge[i] = bd
        charge_consumed[i] = cc
        discharge_delivered[i] = dd
        current_soc = float(np.clip(current_soc + bc - bd,
                                    battery.min_soc_kwh, battery.max_soc_kwh))
        soc_arr[i] = current_soc

        net_demand = load + cc - pv - dd
        grid_import[i] = max(0.0, net_demand)
        grid_export[i] = min(max(0.0, -net_demand), export_limit_kwh)
        import_price_arr[i] = eff_import
        export_price_arr[i] = eff_export
        spot_arr[i] = spot_val
        vpp_ev_arr[i] = ts in vpp_event_ts

    # Baseline (no battery)
    baseline_net = pv_vals - load_vals
    baseline_import = np.where(baseline_net < 0, np.abs(baseline_net), 0.0)
    baseline_export = np.where(baseline_net >= 0, baseline_net, 0.0)

    result = SimResult(
        timestamps=ts_vals,
        pv_kwh=pv_vals,
        non_ev_load_kwh=nev_vals,
        ev_kwh=ev_vals,
        load_kwh=load_vals,
        soc_kwh=soc_arr,
        battery_charge_kwh=batt_charge,
        battery_discharge_kwh=batt_discharge,
        charge_consumed_kwh=charge_consumed,
        discharge_delivered_kwh=discharge_delivered,
        grid_import_kwh=grid_import,
        grid_export_kwh=grid_export,
        baseline_import_kwh=baseline_import,
        baseline_export_kwh=baseline_export,
        import_price=import_price_arr,
        spot_price=spot_arr,
        vpp_event=vpp_ev_arr,
    )

    # ── Summary / KPIs ──────────────────────────────────────────────
    n_years = max(1, len(set(years)) if years else data["year"].nunique())
    n_days = max(1, (pd.Timestamp(ts_vals[-1]) - pd.Timestamp(ts_vals[0])).days)

    total_pv   = float(pv_vals.sum())
    total_load = float(load_vals.sum())
    bl_imp = float(baseline_import.sum())
    bl_exp = float(baseline_export.sum())
    bt_imp = float(grid_import.sum())
    bt_exp = float(grid_export.sum())
    total_charge_kwh    = float(batt_charge.sum())
    total_discharge_kwh = float(batt_discharge.sum())
    total_throughput    = total_charge_kwh + total_discharge_kwh

    # Effective import price: use spot array where available, else tariff.
    # For ZeroHero the baseline household is also on that plan, so their
    # free window imports are free too — compute per-interval.
    if strategy_name == "ZeroHero":
        _free_window = (hour_vals >= tariff.free_start_hour) & (hour_vals < tariff.free_end_hour)
        _bl_price_arr = np.where(_free_window, 0.0, tariff.flat_rate)
        bl_imp_cost = float((baseline_import * _bl_price_arr).sum())
        _export_window = (hour_vals >= tariff.export_start_hour) & (hour_vals < tariff.export_end_hour)
        _bl_exp_rate = np.where(_export_window, tariff.peak_export_rate, tariff.offpeak_export_rate)
        bl_exp_rev = float((baseline_export * _bl_exp_rate).sum())
    else:
        bl_imp_cost = bl_imp * tariff.flat_rate
        bl_exp_rev  = bl_exp * tariff.export_rate
    baseline_net_cost = bl_imp_cost - bl_exp_rev + n_days * tariff.daily_supply

    bt_imp_cost = float((grid_import * import_price_arr).sum())
    bt_exp_rev  = float((grid_export * export_price_arr).sum())
    # Clamp NaN contributions
    if np.isnan(bt_imp_cost): bt_imp_cost = float((grid_import * tariff.flat_rate).sum())
    if np.isnan(bt_exp_rev):  bt_exp_rev  = float(grid_export.sum() * tariff.export_rate)

    battery_net_cost = bt_imp_cost - bt_exp_rev + n_days * tariff.daily_supply

    bill_savings = baseline_net_cost - battery_net_cost

    # ── Detailed financial breakdown ──────────────────────────────────
    # Determine peak/off-peak hours
    hours = pd.to_datetime(ts_vals).hour
    is_peak = ((hours >= tariff.peak_start_hour) & (hours < tariff.peak_end_hour))

    # Baseline financial breakdown
    bl_peak_import = float(baseline_import[is_peak].sum())
    bl_offpeak_import = float(baseline_import[~is_peak].sum())
    bl_peak_spend = bl_peak_import * tariff.peak_rate
    bl_offpeak_spend = bl_offpeak_import * tariff.offpeak_rate
    bl_daily_charge = n_days * tariff.daily_supply
    bl_feedin_revenue = bl_exp_rev

    # Battery scenario financial breakdown
    bt_peak_import = float(grid_import[is_peak].sum())
    bt_offpeak_import = float(grid_import[~is_peak].sum())
    bt_peak_spend = float((grid_import[is_peak] * import_price_arr[is_peak]).sum())
    bt_offpeak_spend = float((grid_import[~is_peak] * import_price_arr[~is_peak]).sum())
    if np.isnan(bt_peak_spend): bt_peak_spend = bt_peak_import * tariff.peak_rate
    if np.isnan(bt_offpeak_spend): bt_offpeak_spend = bt_offpeak_import * tariff.offpeak_rate
    bt_daily_charge = n_days * tariff.daily_supply
    bt_feedin_revenue = bt_exp_rev

    # Avoided usage cost (reduction in import costs)
    avoided_usage_cost = (bl_peak_spend + bl_offpeak_spend) - (bt_peak_spend + bt_offpeak_spend)

    # VPP revenue
    VPP_PAYMENT = 0.50  # $/kWh dispatched in events
    vpp_rev = float((discharge_delivered[vpp_ev_arr] * VPP_PAYMENT).sum()) if is_vpp else 0.0

    # ZeroHero bonus: $1 per day with no import during bonus window
    if strategy_name == "ZeroHero":
        df_temp = pd.DataFrame({
            'date': pd.to_datetime(ts_vals).date,
            'hour': hour_vals,
            'grid_import': grid_import
        })
        bonus_window = df_temp[(df_temp['hour'] >= tariff.bonus_start_hour) & (df_temp['hour'] < tariff.bonus_end_hour)]
        daily_bonus_import = bonus_window.groupby('date')['grid_import'].sum()
        days_with_bonus = (daily_bonus_import == 0).sum()
        zerohero_bonus = days_with_bonus * tariff.bonus_import_amount  # configurable bonus per day
        vpp_rev += zerohero_bonus

    # Fixed O&M cost (NREL approach: degradation as 2.5% of capital per year)
    fixed_om_cost = battery.fixed_om_pct_capital * battery.installed_cost_aud

    net_benefit = bill_savings + vpp_rev - fixed_om_cost  # replacement_cost added later after cycles calculated
    annual_benefit = net_benefit / n_years

    # Grid-charged fraction (bus-side denominator)
    pv_surplus = np.clip(pv_vals - nev_vals, 0.0, None)
    grid_charge_kwh = np.clip(charge_consumed - pv_surplus, 0.0, None).sum()
    total_charge_consumed = charge_consumed.sum()
    grid_charge_pct = (min(grid_charge_kwh / total_charge_consumed, 1.0) * 100
                       if total_charge_consumed > 0 else 0.0)

    cycles = total_charge_kwh / battery.usable_kwh if battery.usable_kwh > 0 else 0.0

    # Replacement cost if battery life exceeded within analysis period
    # cycles is total cycles over n_years, so annual_cycles = cycles / n_years
    annual_cycles = cycles / n_years
    replacement_cost = battery.installed_cost_aud if annual_cycles > battery.rated_cycles else 0.0

    # Adjust net_benefit for replacement cost
    net_benefit -= replacement_cost
    annual_benefit = net_benefit / n_years
    self_suff = (1 - bt_imp / total_load) * 100 if total_load > 0 else 0.0
    self_cons = (1 - bt_exp / total_pv) * 100 if total_pv > 0 else 0.0
    eff_val   = annual_benefit / (total_charge_kwh / n_years) if total_charge_kwh > 0 else 0.0
    payback   = (battery.installed_cost_aud / annual_benefit
                 if annual_benefit > 0 else float("inf"))

    batt_label = f"{battery.capacity_kwh:.0f} kWh"
    summary = SimSummary(
        label=f"{strategy_name} / {batt_label}",
        strategy=strategy_name,
        battery_label=batt_label,
        capacity_kwh=battery.capacity_kwh,
        installed_cost=battery.installed_cost_aud,
        years=n_years,
        total_pv_kwh=total_pv / n_years,
        total_load_kwh=total_load / n_years,
        baseline_import_kwh=bl_imp / n_years,
        baseline_export_kwh=bl_exp / n_years,
        battery_import_kwh=bt_imp / n_years,
        battery_export_kwh=bt_exp / n_years,
        baseline_net_cost=baseline_net_cost / n_years,
        battery_net_cost=battery_net_cost / n_years,
        bill_savings=bill_savings / n_years,
        vpp_revenue=vpp_rev / n_years,
        fixed_om_cost=fixed_om_cost / n_years,
        replacement_cost=replacement_cost / n_years,
        net_annual_benefit=annual_benefit,
        simple_payback_years=payback,
        cycles=cycles / n_years,
        self_sufficiency_pct=self_suff,
        self_consumption_pct=self_cons,
        grid_charge_pct=grid_charge_pct,
        effective_value_per_kwh=eff_val,
        # Detailed financial breakdown (annual averages)
        baseline_daily_charge=bl_daily_charge / n_years,
        baseline_peak_spend=bl_peak_spend / n_years,
        baseline_offpeak_spend=bl_offpeak_spend / n_years,
        baseline_feedin_revenue=bl_feedin_revenue / n_years,
        battery_daily_charge=bt_daily_charge / n_years,
        battery_peak_spend=bt_peak_spend / n_years,
        battery_offpeak_spend=bt_offpeak_spend / n_years,
        battery_feedin_revenue=bt_feedin_revenue / n_years,
        avoided_usage_cost=avoided_usage_cost / n_years,
    )
    return result, summary


# =====================================================================
# CASH-FLOW MODEL
# =====================================================================

def build_cashflow(summary: SimSummary, fin: FinanceConfig) -> pd.DataFrame:
    rows = []
    cumulative = -summary.installed_cost
    disc_rate = fin.discount_rate_pct / 100.0
    elec_esc  = fin.electricity_escalation_pct / 100.0
    degrade   = fin.battery_degradation_pct_pa / 100.0

    for yr in range(0, fin.analysis_years + 1):
        if yr == 0:
            rows.append({
                "Year": 0,
                "Net Benefit ($)": 0.0,
                "Degradation Factor": 1.0,
                "Price Escalation": 1.0,
                "Adjusted Benefit ($)": 0.0,
                "Residual ($)": 0.0,
                "Cash Flow ($)": -summary.installed_cost,
                "Cumulative ($)": cumulative,
                "Discount Factor": 1.0,
                "Discounted CF ($)": -summary.installed_cost,
            })
            continue

        deg_factor  = max(0.0, 1.0 - degrade * yr)
        price_factor = (1.0 + elec_esc) ** yr
        adj_benefit  = summary.net_annual_benefit * deg_factor * price_factor
        residual = (summary.installed_cost * fin.residual_value_pct / 100.0
                    if yr == fin.analysis_years else 0.0)
        cash_flow = adj_benefit + residual
        cumulative += cash_flow
        disc_factor = 1.0 / ((1.0 + disc_rate) ** yr)

        rows.append({
            "Year": yr,
            "Net Benefit ($)": summary.net_annual_benefit,
            "Degradation Factor": deg_factor,
            "Price Escalation": price_factor,
            "Adjusted Benefit ($)": adj_benefit,
            "Residual ($)": residual,
            "Cash Flow ($)": cash_flow,
            "Cumulative ($)": cumulative,
            "Discount Factor": disc_factor,
            "Discounted CF ($)": cash_flow * disc_factor,
        })

    cf = pd.DataFrame(rows)
    cf["Cumulative Discounted ($)"] = cf["Discounted CF ($)"].cumsum()
    return cf


def compute_irr(cashflows, max_iter=200, tol=1e-6):
    if not cashflows or all(c == 0 for c in cashflows):
        return None
    r = 0.10
    for _ in range(max_iter):
        npv  = sum(c / (1 + r) ** t for t, c in enumerate(cashflows))
        dnpv = sum(-t * c / (1 + r) ** (t + 1) for t, c in enumerate(cashflows))
        if abs(dnpv) < 1e-12:
            return None
        r_new = r - npv / dnpv
        if abs(r_new - r) < tol:
            return r_new
        r = r_new
    return None


# =====================================================================
# PLOTLY CHART BUILDERS
# =====================================================================

def plot_energy_profile(result: SimResult, start_date, end_date):
    ts = pd.to_datetime(result.timestamps)
    mask = ((ts >= pd.Timestamp(start_date)) &
            (ts <= pd.Timestamp(end_date) + pd.Timedelta(days=1)))

    fig = make_subplots(
        rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.06,
        subplot_titles=("Energy Flows (kW)",
                        "Grid Import / Export (kW)", "Battery State of Charge (kWh)"),
        row_heights=[0.4, 0.3, 0.3],
    )
    fig.add_trace(go.Scatter(
        x=ts[mask], y=result.load_kwh[mask], name="Total Load",
        line=dict(color=COLOURS["load"], width=1), fill="tozeroy",
        fillcolor="rgba(59,130,246,0.15)"), row=1, col=1)
    fig.add_trace(go.Scatter(
        x=ts[mask], y=result.pv_kwh[mask], name="PV Generation",
        line=dict(color=COLOURS["solar"], width=1.5)), row=1, col=1)
    if result.ev_kwh[mask].sum() > 0:
        fig.add_trace(go.Scatter(
            x=ts[mask], y=result.ev_kwh[mask], name="EV Charging",
            line=dict(color=COLOURS["ev"], width=1, dash="dot")), row=1, col=1)

    fig.add_trace(go.Scatter(
        x=ts[mask], y=result.grid_import_kwh[mask] * 12, name="Grid Import (w/ battery)",
        line=dict(color=COLOURS["import"], width=1), fill="tozeroy",
        fillcolor="rgba(239,68,68,0.12)"), row=2, col=1)
    fig.add_trace(go.Scatter(
        x=ts[mask], y=-result.grid_export_kwh[mask] * 12, name="Grid Export (w/ battery)",
        line=dict(color=COLOURS["export"], width=1), fill="tozeroy",
        fillcolor="rgba(16,185,129,0.12)"), row=2, col=1)
    fig.add_trace(go.Scatter(
        x=ts[mask], y=result.baseline_import_kwh[mask] * 12, name="Baseline Import",
        line=dict(color=COLOURS["baseline"], width=1, dash="dash")), row=2, col=1)

    # VPP event shading
    if result.vpp_event[mask].any():
        vpp_ts = ts[mask][result.vpp_event[mask]]
        fig.add_trace(go.Scatter(
            x=vpp_ts, y=np.zeros(len(vpp_ts)), name="VPP Event",
            mode="markers", marker=dict(color="orange", size=6, symbol="triangle-up"),
        ), row=2, col=1)

    fig.add_trace(go.Scatter(
        x=ts[mask], y=result.soc_kwh[mask], name="Battery SoC",
        line=dict(color=COLOURS["soc"], width=2), fill="tozeroy",
        fillcolor="rgba(99,102,241,0.18)"), row=3, col=1)

    fig.update_layout(height=750, template="plotly_white",
                      legend=dict(orientation="h", y=-0.08),
                      margin=dict(t=40, b=60))
    fig.update_yaxes(title_text="kW", row=1, col=1)
    fig.update_yaxes(title_text="kW", row=2, col=1)
    fig.update_yaxes(title_text="kWh", row=3, col=1)
    return fig


def plot_daily_summary(result: SimResult):
    ts = pd.Series(pd.to_datetime(result.timestamps))
    daily = pd.DataFrame({
        "date":      ts.dt.date,
        "pv":        result.pv_kwh,
        "load":      result.load_kwh,
        "import":    result.grid_import_kwh,
        "export":    result.grid_export_kwh,
        "bl_import": result.baseline_import_kwh,
    }).groupby("date").sum().reset_index()

    fig = go.Figure()
    fig.add_trace(go.Bar(x=daily["date"], y=daily["pv"],
                         name="PV Generation", marker_color=COLOURS["solar"], opacity=0.8))
    fig.add_trace(go.Bar(x=daily["date"], y=daily["load"],
                         name="Load", marker_color=COLOURS["load"], opacity=0.8))
    fig.add_trace(go.Scatter(x=daily["date"], y=daily["import"],
                             name="Grid Import (w/ battery)",
                             line=dict(color=COLOURS["import"], width=2)))
    fig.add_trace(go.Scatter(x=daily["date"], y=daily["bl_import"],
                             name="Baseline Import",
                             line=dict(color=COLOURS["baseline"], width=2, dash="dash")))
    fig.update_layout(barmode="group", height=400, template="plotly_white",
                      title="Daily Energy Totals", yaxis_title="kWh",
                      legend=dict(orientation="h", y=-0.15))
    return fig


def plot_monthly_savings(result: SimResult, tariff: TariffConfig):
    ts = pd.Series(pd.to_datetime(result.timestamps))
    monthly = pd.DataFrame({
        "month":     ts.dt.to_period("M").astype(str),
        "bl_import": result.baseline_import_kwh,
        "bl_export": result.baseline_export_kwh,
        "bt_import": result.grid_import_kwh,
        "bt_export": result.grid_export_kwh,
    }).groupby("month").sum().reset_index()

    monthly["baseline_cost"] = (monthly["bl_import"] * tariff.flat_rate
                                - monthly["bl_export"] * tariff.export_rate)
    monthly["battery_cost"]  = (monthly["bt_import"] * tariff.flat_rate
                                - monthly["bt_export"] * tariff.export_rate)
    monthly["saving"] = monthly["baseline_cost"] - monthly["battery_cost"]

    fig = go.Figure()
    fig.add_trace(go.Bar(x=monthly["month"], y=monthly["baseline_cost"],
                         name="Baseline Cost", marker_color=COLOURS["baseline"]))
    fig.add_trace(go.Bar(x=monthly["month"], y=monthly["battery_cost"],
                         name="With Battery", marker_color=COLOURS["battery"]))
    fig.add_trace(go.Scatter(x=monthly["month"], y=monthly["saving"],
                             name="Monthly Saving",
                             line=dict(color=COLOURS["saving"], width=3), yaxis="y2"))
    fig.update_layout(
        barmode="group", height=400, template="plotly_white",
        title="Monthly Electricity Cost & Savings", yaxis_title="Cost ($)",
        yaxis2=dict(title="Saving ($)", overlaying="y", side="right"),
        legend=dict(orientation="h", y=-0.2))
    return fig


def plot_cashflow(cf: pd.DataFrame):
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.12,
                        subplot_titles=("Annual Cash Flow", "Cumulative Position"),
                        row_heights=[0.45, 0.55])
    fig.add_trace(go.Bar(
        x=cf["Year"], y=cf["Cash Flow ($)"], name="Nominal Cash Flow",
        marker_color=[COLOURS["import"] if v < 0 else COLOURS["saving"]
                      for v in cf["Cash Flow ($)"]],
    ), row=1, col=1)
    fig.add_trace(go.Scatter(
        x=cf["Year"], y=cf["Cumulative ($)"], name="Cumulative (nominal)",
        line=dict(color=COLOURS["saving"], width=3)), row=2, col=1)
    fig.add_trace(go.Scatter(
        x=cf["Year"], y=cf["Cumulative Discounted ($)"],
        name="Cumulative (discounted)",
        line=dict(color=COLOURS["npv"], width=3, dash="dash")), row=2, col=1)
    fig.add_hline(y=0, line_dash="dot", line_color="grey", row=2, col=1)
    fig.update_layout(height=550, template="plotly_white",
                      legend=dict(orientation="h", y=-0.1),
                      margin=dict(t=40, b=60))
    fig.update_yaxes(title_text="$", row=1, col=1)
    fig.update_yaxes(title_text="$", row=2, col=1)
    fig.update_xaxes(title_text="Year", row=2, col=1)
    return fig


def plot_scenario_comparison(summaries: List[SimSummary]):
    labels = [s.label for s in summaries]
    fig = make_subplots(
        rows=2, cols=2,
        subplot_titles=("Net Annual Benefit ($)", "Simple Payback (years)",
                        "Self-Sufficiency (%)", "Battery Cycles / year"),
        vertical_spacing=0.18, horizontal_spacing=0.12,
    )
    fig.add_trace(go.Bar(x=labels, y=[s.net_annual_benefit for s in summaries],
                         marker_color=COLOURS["saving"], showlegend=False), row=1, col=1)
    fig.add_trace(go.Bar(x=labels, y=[min(s.simple_payback_years, 50) for s in summaries],
                         marker_color=COLOURS["import"], showlegend=False), row=1, col=2)
    fig.add_trace(go.Bar(x=labels, y=[s.self_sufficiency_pct for s in summaries],
                         marker_color=COLOURS["solar"], showlegend=False), row=2, col=1)
    fig.add_trace(go.Bar(x=labels, y=[s.cycles for s in summaries],
                         marker_color=COLOURS["soc"], showlegend=False), row=2, col=2)
    fig.update_layout(height=500, template="plotly_white", margin=dict(t=50))
    return fig


# =====================================================================
# FORMATTING HELPERS
# =====================================================================

def _fmt_currency(v): return f"${v:,.2f}"
def _fmt_years(v): return f"{v:.1f} yrs" if v < 50 else ">50 yrs"


# =====================================================================
# MAIN APP
# =====================================================================

def main():
    st.title("🔋 Battery Storage Simulator")
    st.caption("Deterministic 5-minute interval simulation · Five operational paradigms")

    # ── Initialize session state (sticky settings across reruns) ──
    # Seed from disk on first load so settings survive page reloads.
    _saved = _load_persisted_settings()
    for _k, _v in _saved.items():
        if _k not in st.session_state:
            st.session_state[_k] = _v

    if "data_source" not in st.session_state:
        st.session_state.data_source = "Processed Parquet files"
    if "data_dir" not in st.session_state:
        st.session_state.data_dir = _DEFAULT_DATA_DIR
    if "parquet_choice" not in st.session_state:
        st.session_state.parquet_choice = "Typical year (forward simulation)"
    if "parquet_file" not in st.session_state:
        st.session_state.parquet_file = "typical_year_5min.parquet"
    if "solar_file" not in st.session_state:
        st.session_state.solar_file = "Solar_data.csv"
    if "jemena_imp_file" not in st.session_state:
        st.session_state.jemena_imp_file = "Jemena_import.csv"
    if "jemena_exp_file" not in st.session_state:
        st.session_state.jemena_exp_file = "Jemena_export.csv"
    if "ev_file" not in st.session_state:
        st.session_state.ev_file = "EV_charger_transactions.csv"
    if "hist_file" not in st.session_state:
        st.session_state.hist_file = "historical_simulation_results.csv"
    if "capacity" not in st.session_state:
        st.session_state.capacity = 10.0
    if "charge_rate" not in st.session_state:
        st.session_state.charge_rate = 5.0
    if "discharge_rate" not in st.session_state:
        st.session_state.discharge_rate = 5.0
    if "grid_export_limit" not in st.session_state:
        st.session_state.grid_export_limit = 5.0
    if "min_soc" not in st.session_state:
        st.session_state.min_soc = 10
    if "max_soc" not in st.session_state:
        st.session_state.max_soc = 100
    if "initial_soc" not in st.session_state:
        st.session_state.initial_soc = 10
    if "efficiency" not in st.session_state:
        st.session_state.efficiency = 90
    if "degrad_cost" not in st.session_state:
        st.session_state.degrad_cost = DEFAULT_DEGRAD_COST
    if "installed_cost" not in st.session_state:
        st.session_state.installed_cost = 10000
    if "flat_rate" not in st.session_state:
        st.session_state.flat_rate = DEFAULT_FLAT_RATE
    if "export_rate" not in st.session_state:
        st.session_state.export_rate = DEFAULT_EXPORT_RATE
    if "peak_export_rate" not in st.session_state:
        st.session_state.peak_export_rate = 0.15
    if "offpeak_export_rate" not in st.session_state:
        st.session_state.offpeak_export_rate = DEFAULT_EXPORT_RATE
    if "daily_supply" not in st.session_state:
        st.session_state.daily_supply = DEFAULT_DAILY_SUPPLY
    if "peak_rate" not in st.session_state:
        st.session_state.peak_rate = DEFAULT_PEAK_RATE
    if "offpeak_rate" not in st.session_state:
        st.session_state.offpeak_rate = DEFAULT_OFFPEAK_RATE
    if "peak_start" not in st.session_state:
        st.session_state.peak_start = 15
    if "peak_end" not in st.session_state:
        st.session_state.peak_end = 21
    if "free_start" not in st.session_state:
        st.session_state.free_start = 11
    if "free_end" not in st.session_state:
        st.session_state.free_end = 14
    if "export_start" not in st.session_state:
        st.session_state.export_start = 18
    if "export_end" not in st.session_state:
        st.session_state.export_end = 20
    if "bonus_start" not in st.session_state:
        st.session_state.bonus_start = 18
    if "bonus_end" not in st.session_state:
        st.session_state.bonus_end = 20
    if "bonus_import_amount" not in st.session_state:
        st.session_state.bonus_import_amount = 1.0
    if "strategy" not in st.session_state:
        st.session_state.strategy = "Passive"
    if "vpp_events" not in st.session_state:
        st.session_state.vpp_events = 30
    if "ev_enabled" not in st.session_state:
        st.session_state.ev_enabled = False
    if "ev_daily_kwh" not in st.session_state:
        st.session_state.ev_daily_kwh = 8.0
    if "ev_charge_rate_kw" not in st.session_state:
        st.session_state.ev_charge_rate_kw = 7.2
    if "ev_window" not in st.session_state:
        st.session_state.ev_window = "Overnight (10 pm – 6 am)"
    if "analysis_years" not in st.session_state:
        st.session_state.analysis_years = 15
    if "discount_rate" not in st.session_state:
        st.session_state.discount_rate = 5.0
    if "elec_escalation" not in st.session_state:
        st.session_state.elec_escalation = 3.0
    if "degradation_pa" not in st.session_state:
        st.session_state.degradation_pa = 2.0
    if "residual_pct" not in st.session_state:
        st.session_state.residual_pct = 0.0
    if "use_actual_prices" not in st.session_state:
        st.session_state.use_actual_prices = True
    if "prices_file" not in st.session_state:
        st.session_state.prices_file = "prices_vic1_trading_5min_20200101_20251130.parquet"

    with st.sidebar:

        # ── Data source ───────────────────────────────────────────
        st.header("📂 Data Source")
        data_source = st.radio(
            "Load from",
            ["Processed Parquet files", "Raw CSVs (slow)"],
            help="Parquet files are pre-processed by the pipeline scripts and load instantly.",
            key="data_source",
        )

        data_dir = st.text_input(
            "Data directory", value=st.session_state.data_dir,
            help="Folder containing data files",
            key="data_dir")

        if data_source == "Processed Parquet files":
            parquet_options = {
                "Typical year (forward simulation)": "typical_year_5min.parquet",
                "Interval truth (2024 actuals)":     "interval_truth_5min.parquet",
            }
            parquet_choice = st.selectbox("Dataset", list(parquet_options.keys()))
            parquet_file = st.text_input(
                "Parquet filename", value=parquet_options.get(parquet_choice, parquet_options[list(parquet_options.keys())[0]]),
                disabled=True)
            parquet_path = os.path.join(data_dir, parquet_file)
        else:
            solar_file      = st.text_input("Solar CSV", value=st.session_state.solar_file, key="solar_file")
            jemena_imp_file = st.text_input("Jemena Import CSV", value=st.session_state.jemena_imp_file, key="jemena_imp_file")
            jemena_exp_file = st.text_input("Jemena Export CSV", value=st.session_state.jemena_exp_file, key="jemena_exp_file")
            ev_file         = st.text_input("EV CSV", value=st.session_state.ev_file, key="ev_file")

        hist_file = st.text_input("Historical Results CSV",
                                  value=st.session_state.hist_file,
                                  key="hist_file")

        with st.expander("⚡ Spot Prices (Wholesale)", expanded=True):
            use_actual_prices = st.checkbox(
                "Use actual NEM 5-min spot prices",
                value=st.session_state.use_actual_prices,
                key="use_actual_prices",
                help=(
                    "Overlay real NEM dispatch prices from a separate parquet file. "
                    "Strongly recommended for the Wholesale (Amber-style) strategy. "
                    "The typical-year dataset uses slot-averaged prices that suppress "
                    "spikes and understate arbitrage value by ~3–5×."
                ),
            )
            prices_file = st.text_input(
                "Prices filename",
                value=st.session_state.prices_file,
                key="prices_file",
                disabled=not use_actual_prices,
                help="Parquet file in the data directory. Must contain columns: timestamp, spot_price_kwh.",
            )

        # ── Battery ───────────────────────────────────────────────
        with st.expander("⚙️ Battery Settings", expanded=True):
            st.header("⚙️ Battery")
            capacity       = st.slider("Capacity (kWh)", 3.0, 60.0, value=st.session_state.capacity, step=0.5, key="capacity")
            charge_rate    = st.slider("Max Charge Rate (kW)", 1.0, 30.0,
                                       value=st.session_state.charge_rate, step=0.5, key="charge_rate")
            discharge_rate = st.slider("Max Battery Discharge Rate (kW)", 1.0, 30.0,
                                       value=st.session_state.discharge_rate, step=0.5, key="discharge_rate",
                                       help="Maximum power the battery can discharge (hardware limit).")
            grid_export_limit = st.slider("Grid Export Limit (kW)", 0.0, 30.0,
                                          value=st.session_state.grid_export_limit, step=0.5,
                                          key="grid_export_limit",
                                          help="Maximum power that can be exported to the grid (DNSP connection limit). "
                                               "Set lower than the battery discharge rate to serve internal load while exporting.")
            min_soc        = st.slider("Min SoC (%)", 0, 30, value=st.session_state.min_soc, step=5, key="min_soc")
            max_soc        = st.slider("Max SoC (%)", 70, 100, value=st.session_state.max_soc, step=5, key="max_soc")
            initial_soc    = st.slider("Initial SoC (%)", 0, 100, value=st.session_state.initial_soc, step=5, key="initial_soc")
            efficiency     = st.slider("Round-trip Efficiency (%)", 70, 98, value=st.session_state.efficiency, step=1, key="efficiency") / 100.0
            degrad_cost    = st.number_input(
                "Degradation cost ($/kWh throughput)", 0.00, 0.30,
                value=st.session_state.degrad_cost, step=0.01, format="%.2f",
                help="Amortised cost of capacity fade per kWh cycled.",
                key="degrad_cost")

        # ── Strategy ──────────────────────────────────────────────
        st.header("📋 Strategy")
        strategy = st.selectbox(
            "Strategy", list(STRATEGIES.keys()),
            index=list(STRATEGIES.keys()).index(st.session_state.strategy) if st.session_state.strategy in STRATEGIES else 0,
            help=(
                "Passive: factory firmware rules — baseline.\n"
                "PV Buffer: maximise solar self-consumption.\n"
                "ToU Optimised: minimise bill using tariff schedule.\n"
                "Wholesale: arbitrage against 5-min spot prices.\n"
                "VPP: ToU base + external dispatch events.\n"
                "ZeroHero: Charge during free window, export during export window, off-peak charge."
            ),
            key="strategy"
        )

        # ── Tariff & Costs ────────────────────────────────────────
        with st.expander("💰 Tariff & Costs", expanded=True):
            st.header("💰 Tariff & Costs")
            installed_cost = st.number_input("Installed Cost ($)", 2000, 50000, value=st.session_state.installed_cost, step=500, key="installed_cost")
            flat_rate   = st.number_input("Flat Import Rate ($/kWh)", 0.10, 0.60,
                                          value=st.session_state.flat_rate, step=0.01, format="%.2f", key="flat_rate")
            daily_supply = st.number_input("Daily Supply Charge ($/day)", 0.00, 3.00,
                                           value=st.session_state.daily_supply, step=0.05, format="%.2f", key="daily_supply")
        with st.expander("⏰ ToU / Peak Settings", expanded=False):
            st.caption("Used by ToU Optimised, VPP, and Wholesale strategies.")
            peak_rate    = st.number_input("Peak Rate ($/kWh)", 0.10, 1.00,
                                           value=st.session_state.peak_rate, step=0.01, format="%.2f", key="peak_rate")
            offpeak_rate = st.number_input("Off-peak Rate ($/kWh)", 0.05, 0.50,
                                           value=st.session_state.offpeak_rate, step=0.01, format="%.2f", key="offpeak_rate")
            peak_export_rate = st.number_input("Peak Feed-in Tariff ($/kWh)", 0.00, 0.50,
                                               value=0.15, step=0.01, format="%.2f", key="peak_export_rate")
            offpeak_export_rate = st.number_input("Off-peak Feed-in Tariff ($/kWh)", 0.00, 0.20,
                                                  value=st.session_state.export_rate, step=0.01, format="%.2f", key="offpeak_export_rate")
            peak_start   = st.number_input("Peak start (hour, 24h)", 0, 23, value=st.session_state.peak_start, key="peak_start")
            peak_end     = st.number_input("Peak end (hour, 24h)", 1, 24, value=st.session_state.peak_end, key="peak_end")


        with st.expander("🏭 VPP Settings", expanded=False):
            st.caption("Only affects the VPP strategy.")
            vpp_events = st.slider("Events per year", 0, 60, value=st.session_state.vpp_events, step=5, key="vpp_events")

        with st.expander("🔋 ZeroHero Settings", expanded=False):
            st.caption("Specific to ZeroHero strategy.")
            free_start = st.number_input("Free power start (hour, 24h)", 0, 23, value=st.session_state.free_start, key="free_start")
            free_end = st.number_input("Free power end (hour, 24h)", 1, 24, value=st.session_state.free_end, key="free_end")
            export_start = st.number_input("Export peak start (hour, 24h)", 0, 23, value=st.session_state.export_start, key="export_start")
            export_end = st.number_input("Export peak end (hour, 24h)", 1, 24, value=st.session_state.export_end, key="export_end")
            bonus_start = st.number_input("Bonus non-import start (hour, 24h)", 0, 23, value=st.session_state.bonus_start, key="bonus_start")
            bonus_end = st.number_input("Bonus non-import end (hour, 24h)", 1, 24, value=st.session_state.bonus_end, key="bonus_end")
            bonus_import_amount = st.number_input("Bonus import amount ($/day)", 0.0, 10.0, value=st.session_state.bonus_import_amount, step=0.1, key="bonus_import_amount")


        # ── EV Load ───────────────────────────────────────────────
        with st.expander("🚗 EV Load", expanded=False):
            ev_enabled = st.checkbox(
                "Add synthetic EV load",
                value=st.session_state.ev_enabled,
                help=(
                    "Overlay a synthetic electric vehicle charging profile on top of "
                    "the household load in the dataset. Use this when your data does "
                    "not already contain EV charging, or to model a new EV addition."
                ),
                key="ev_enabled",
            )
            if ev_enabled:
                ev_daily_kwh = st.slider(
                    "Daily charge requirement (kWh/day)", 2.0, 30.0, value=st.session_state.ev_daily_kwh, step=0.5,
                    help=(
                        "Energy needed per day. Typical Australian EV: ~40–50 km/day "
                        "at ~16 kWh/100 km ≈ 7–8 kWh/day. Long-range or high-km "
                        "drivers may need 12–20 kWh/day."
                    ),
                    key="ev_daily_kwh",
                )
                ev_charge_rate_kw = st.slider(
                    "Max charge rate (kW)", 1.4, 22.0, value=st.session_state.ev_charge_rate_kw, step=0.2,
                    help=(
                        "Home charger power limit. "
                        "1.4 kW = 10A slow; 7.2 kW = 32A single-phase (most common); "
                        "22 kW = 32A three-phase."
                    ),
                    key="ev_charge_rate_kw",
                )
                with st.expander("☀️ Solar Charging Window", expanded=False):
                    ev_window_options = [
                        "Overnight (10 pm – 6 am)",
                        "Solar hours (9 am – 4 pm)",
                        "Off-peak shoulders (10 pm – 7 am + 10 am – 3 pm)",
                        "Unrestricted (cheapest hours)",
                    ]
                    ev_window = st.selectbox(
                        "Charging window",
                        ev_window_options,
                        index=ev_window_options.index(st.session_state.ev_window) if st.session_state.ev_window in ev_window_options else 0,
                        help=(
                            "When the EV is allowed to charge. "
                            "'Overnight' suits flat-rate or ToU tariffs. "
                            "'Solar hours' maximises self-consumption with PV Buffer strategy. "
                            "'Unrestricted' lets the Wholesale strategy schedule freely."
                        ),
                        key="ev_window",
                    )
            else:
                ev_daily_kwh = 0.0
                ev_charge_rate_kw = 7.2
                ev_window = "Overnight (10 pm – 6 am)"

        # ── Finance ───────────────────────────────────────────────
        st.header("📈 Finance")
        with st.expander("Cash-flow assumptions", expanded=False):
            analysis_years  = st.slider("Analysis period (years)", 5, 30, value=st.session_state.analysis_years, step=1, key="analysis_years")
            discount_rate   = st.number_input("Discount rate (%)", 0.0, 15.0, value=st.session_state.discount_rate, step=0.5,
                                              format="%.1f", key="discount_rate")
            elec_escalation = st.number_input("Electricity escalation (%/yr)", 0.0, 10.0,
                                              value=st.session_state.elec_escalation, step=0.5, format="%.1f", key="elec_escalation")
            degradation_pa  = st.number_input("Battery degradation (%/yr)", 0.0, 5.0, value=st.session_state.degradation_pa,
                                              step=0.5, format="%.1f", key="degradation_pa")
            residual_pct    = st.number_input("Residual value (% of cost)", 0.0, 50.0, value=st.session_state.residual_pct,
                                              step=5.0, format="%.0f", key="residual_pct")

        # Persist settings to disk so they survive page reloads.
        _save_persisted_settings()

        st.header("📅 Period")

    # ── Load data ─────────────────────────────────────────────────────
    if data_source == "Processed Parquet files":
        if not os.path.exists(parquet_path):
            st.error(f"**Parquet file not found:** `{parquet_path}`\n\n"
                     "Run the pipeline scripts to generate it:\n"
                     "```\npython scripts\\build_typical_year.py ...\n```")
            st.stop()

        @st.cache_data(show_spinner="Loading parquet…")
        def _load_parquet(p):
            return load_from_parquet(p)
        df = _load_parquet(parquet_path)

    else:
        solar_csv      = os.path.join(data_dir, solar_file)
        jemena_imp_csv = os.path.join(data_dir, jemena_imp_file)
        jemena_exp_csv = os.path.join(data_dir, jemena_exp_file)
        ev_csv         = os.path.join(data_dir, ev_file)

        missing = [(lbl, p) for lbl, p in [
            ("Solar", solar_csv), ("Jemena Import", jemena_imp_csv),
            ("Jemena Export", jemena_exp_csv),
        ] if not os.path.exists(p)]
        if missing:
            st.error("**Required CSV files not found:**\n" +
                     "\n".join(f"- {lbl}: `{p}`" for lbl, p in missing))
            st.stop()

        @st.cache_data(show_spinner="Loading and merging CSVs…")
        def _load_csvs(s, ji, je, ev):
            return load_from_csvs(s, ji, je, ev)
        df = _load_csvs(solar_csv, jemena_imp_csv, jemena_exp_csv, ev_csv)

    # ── Inject actual NEM spot prices ────────────────────────────────────
    # Replaces any slot-averaged spot_price_kwh embedded in the dataset with
    # real 5-min NEM dispatch prices, aligned to the dataset's timestamps.
    # This is essential for realistic Wholesale (Amber-style) simulations;
    # the typical-year dataset suppresses price spikes by 3–5× via slot-averaging.
    spot_price_source = "dataset-embedded (slot-averaged)"
    if use_actual_prices:
        prices_path = os.path.join(data_dir, prices_file)
        if os.path.exists(prices_path):
            @st.cache_data(show_spinner="Loading NEM spot prices…")
            def _load_spot_prices(p: str) -> pd.Series:
                dfp = pd.read_parquet(p)
                dfp["timestamp"] = pd.to_datetime(dfp["timestamp"])
                dfp = dfp.sort_values("timestamp").set_index("timestamp")
                if "spot_price_kwh" not in dfp.columns:
                    raise ValueError(
                        f"Spot prices file '{p}' is missing column 'spot_price_kwh'. "
                        "Run normalise_prices_to_5min.py to generate the correct file."
                    )
                return dfp["spot_price_kwh"]

            try:
                actual_prices = _load_spot_prices(prices_path)
                df = df.copy()
                data_ts = pd.DatetimeIndex(pd.to_datetime(df["timestamp"]))
                aligned = actual_prices.reindex(data_ts, method="ffill")
                # Fill any leading NaNs (timestamps before price series starts)
                # with the series mean so simulation doesn't see NaN spot prices.
                fill_val = float(actual_prices.mean())
                df["spot_price_kwh"] = aligned.fillna(fill_val).values
                n_years = actual_prices.index.year.nunique()
                yr_min  = actual_prices.index.year.min()
                yr_max  = actual_prices.index.year.max()
                spot_price_source = (
                    f"actual NEM ({yr_min}–{yr_max}, {n_years} yr, "
                    f"avg ${actual_prices.mean():.4f}/kWh)"
                )
            except Exception as e:
                st.warning(
                    f"Could not load spot prices from `{prices_file}`: {e}. "
                    "Falling back to dataset-embedded prices."
                )
        else:
            st.warning(
                f"Spot prices file not found: `{prices_path}`. "
                "Falling back to dataset-embedded (slot-averaged) prices. "
                "Wholesale results will be conservative — run "
                "`normalise_prices_to_5min.py` to generate the prices file."
            )

    hist_csv = os.path.join(data_dir, hist_file)
    available_years = sorted(df["year"].unique())

    with st.sidebar:
        # Default to 2021-2023 if those years are present; otherwise all years
        _default_years = [y for y in available_years if 2021 <= y <= 2023] or available_years
        selected_years = st.multiselect(
            "Years to simulate",
            available_years,
            default=_default_years,
            help=(
                "Select which calendar years to include in the simulation. "
                "Results are averaged across all selected years. "
                "Default is 2021–2023 (if available)."
            ),
        )

    if not selected_years:
        st.warning("Select at least one year to simulate.")
        st.stop()

    # ── Inject synthetic EV load ──────────────────────────────────────
    if ev_enabled and ev_daily_kwh > 0:
        df = df.copy()

        # Determine allowed charging hours for the selected window
        _ev_window_hours = {
            "Overnight (10 pm – 6 am)":                      set(range(22, 24)) | set(range(0, 6)),
            "Solar hours (9 am – 4 pm)":                     set(range(9, 16)),
            "Off-peak shoulders (10 pm – 7 am + 10 am – 3 pm)": set(range(22, 24)) | set(range(0, 7)) | set(range(10, 15)),
            "Unrestricted (cheapest hours)":                  set(range(0, 24)),
        }
        allowed_hours = _ev_window_hours.get(ev_window, set(range(0, 24)))

        dt_hours = 1 / 12  # 5-minute intervals
        ev_max_kwh_per_interval = ev_charge_rate_kw * dt_hours

        # For each calendar day: distribute ev_daily_kwh evenly across
        # allowed intervals up to the per-interval power cap.
        ts_col = pd.to_datetime(df["timestamp"])
        df["_date"] = ts_col.dt.date
        df["_hour"] = ts_col.dt.hour
        df["_in_window"] = df["_hour"].isin(allowed_hours)

        synth_ev = np.zeros(len(df))

        for date_val, day_idx in df.groupby("_date").groups.items():
            day_mask = df.index.isin(day_idx)
            window_mask = day_mask & df["_in_window"]
            n_window = int(window_mask.sum())
            if n_window == 0:
                continue
            # Fill cheapest intervals first up to cap; simple even-fill here
            # (the strategy layer re-optimises within the window anyway)
            remaining = ev_daily_kwh
            per_interval = min(ev_max_kwh_per_interval, remaining / n_window)
            window_positions = df.index[window_mask].tolist()
            for pos in window_positions:
                if remaining <= 1e-6:
                    break
                alloc = min(per_interval, remaining, ev_max_kwh_per_interval)
                synth_ev[df.index.get_loc(pos)] = alloc
                remaining -= alloc

        df["ev_kwh"] = df["ev_kwh"].fillna(0.0) + synth_ev
        df["load_total_kwh"] = df["non_ev_load_kwh"] + df["ev_kwh"]
        df = df.drop(columns=["_date", "_hour", "_in_window"])

    # ── Build configs ────────────────────────────────────────────────
    battery_cfg = BatteryConfig(
        capacity_kwh=capacity,
        min_soc_pct=float(min_soc),
        max_soc_pct=float(max_soc),
        initial_soc_pct=float(initial_soc),
        charge_rate_kw=charge_rate,
        discharge_rate_kw=discharge_rate,
        grid_export_limit_kw=grid_export_limit,
        round_trip_efficiency=efficiency,
        installed_cost_aud=float(installed_cost),
        degradation_cost_per_kwh=degrad_cost,
        rated_cycles=6000,
        fixed_om_pct_capital=0.025,
    )
    tariff_cfg = TariffConfig(
        flat_rate=flat_rate,
        peak_rate=peak_rate,
        offpeak_rate=offpeak_rate,
        export_rate=offpeak_export_rate,  # Keep for backward compatibility
        peak_export_rate=peak_export_rate,
        offpeak_export_rate=offpeak_export_rate,
        daily_supply=daily_supply,
        peak_start_hour=int(peak_start),
        peak_end_hour=int(peak_end),
        free_start_hour=int(free_start),
        free_end_hour=int(free_end),
        export_start_hour=int(export_start),
        export_end_hour=int(export_end),
        bonus_start_hour=int(bonus_start),
        bonus_end_hour=int(bonus_end),
        bonus_import_amount=bonus_import_amount,
    )
    fin_cfg = FinanceConfig(
        analysis_years=analysis_years,
        discount_rate_pct=discount_rate,
        electricity_escalation_pct=elec_escalation,
        battery_degradation_pct_pa=degradation_pa,
        residual_value_pct=residual_pct,
    )

    # ── Run simulation ───────────────────────────────────────────────
    result, summary = run_simulation(
        df, battery_cfg, tariff_cfg, strategy,
        selected_years, vpp_events_per_year=vpp_events)

    # ── Tabs ─────────────────────────────────────────────────────────
    tab_summary, tab_charts, tab_daily, tab_finance, tab_compare, tab_data = st.tabs([
        "📊 Summary", "📈 Time Series", "📅 Daily / Monthly",
        "💵 Finance & Cash Flow", "⚖️ Scenario Comparison", "🗃️ Raw Data",
    ])

    # ── TAB: Summary ─────────────────────────────────────────────────
    with tab_summary:
        # Spot price status — only highlighted for the wholesale strategy since
        # it's the only one where the price series materially affects results.
        if strategy == "Wholesale (Amber-style)":
            if spot_price_source.startswith("actual"):
                st.success(f"⚡ Spot prices: {spot_price_source}", icon="✅")
            else:
                st.warning(
                    "⚠️ Spot prices: slot-averaged (typical year) — wholesale results "
                    "will be conservative. Enable **actual NEM spot prices** in the "
                    "Data sidebar to get realistic arbitrage estimates.",
                    icon="⚠️",
                )

        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Net Annual Benefit", _fmt_currency(summary.net_annual_benefit))
        c2.metric("Simple Payback", _fmt_years(summary.simple_payback_years))
        c3.metric("Self-Sufficiency", f"{summary.self_sufficiency_pct:.1f}%")
        c4.metric("Self-Consumption", f"{summary.self_consumption_pct:.1f}%")
        c5.metric("Cycles / Year", f"{summary.cycles:.0f}")

        st.divider()
        col_l, col_r = st.columns(2)

        with col_l:
            st.subheader("Energy Balance (annual avg)")
            energy_data = {
                "Metric": ["PV Generation", "Total Load", "Baseline Import",
                           "Battery Import", "Baseline Export", "Battery Export"],
                "kWh/yr": [summary.total_pv_kwh, summary.total_load_kwh,
                           summary.baseline_import_kwh, summary.battery_import_kwh,
                           summary.baseline_export_kwh, summary.battery_export_kwh],
            }
            st.dataframe(pd.DataFrame(energy_data).style.format({"kWh/yr": "{:,.1f}"}),
                         use_container_width=True, hide_index=True)

        with col_r:
            st.subheader("Financial Breakdown (annual avg)")
            
            # Create detailed cost comparison table
            cost_comparison = {
                "Category": [
                    "Daily Charge",
                    "Peak Power Spend", 
                    "Off-Peak Power Spend",
                    "Feed-in Revenue",
                    "Total Electricity Cost",
                    "",
                    "Avoided Usage Cost",
                    "VPP Revenue",
                    "Degradation Cost",
                    "Net Annual Benefit",
                ],
                "Baseline": [
                    _fmt_currency(summary.baseline_daily_charge),
                    _fmt_currency(summary.baseline_peak_spend),
                    _fmt_currency(summary.baseline_offpeak_spend),
                    _fmt_currency(summary.baseline_feedin_revenue),
                    _fmt_currency(summary.baseline_net_cost),
                    "",
                    "",
                    "",
                    "",
                    "",
                ],
                "With Battery": [
                    _fmt_currency(summary.battery_daily_charge),
                    _fmt_currency(summary.battery_peak_spend),
                    _fmt_currency(summary.battery_offpeak_spend),
                    _fmt_currency(summary.battery_feedin_revenue),
                    _fmt_currency(summary.battery_net_cost),
                    "",
                    _fmt_currency(summary.avoided_usage_cost),
                    _fmt_currency(summary.vpp_revenue),
                    _fmt_currency(-summary.fixed_om_cost - summary.replacement_cost),
                    _fmt_currency(summary.net_annual_benefit),
                ],
            }
            
            # Style the dataframe to highlight differences
            df_cost = pd.DataFrame(cost_comparison)
            st.dataframe(df_cost, use_container_width=True, hide_index=True)
            
            # Additional summary metrics
            st.caption(f"**Installed Cost:** {_fmt_currency(summary.installed_cost)} | "
                      f"**Effective Value:** ${summary.effective_value_per_kwh:.3f}/kWh stored | "
                      f"**Grid-Charged:** {summary.grid_charge_pct:.1f}%")

    # ── TAB: Time Series ─────────────────────────────────────────────
    with tab_charts:
        ts_series = pd.to_datetime(result.timestamps)
        min_date = ts_series.min().date()
        max_date = ts_series.max().date()

        col_start, col_end = st.columns(2)
        with col_start:
            start_date = st.date_input("From", min_date, min_value=min_date,
                                       max_value=max_date)
        with col_end:
            default_end = min(start_date + pd.Timedelta(days=7), max_date)
            end_date = st.date_input("To", default_end, min_value=min_date,
                                     max_value=max_date)
        if start_date > end_date:
            st.error("Start date must be before end date.")
        else:
            st.plotly_chart(plot_energy_profile(result, start_date, end_date),
                            use_container_width=True)

    # ── TAB: Daily / Monthly ─────────────────────────────────────────
    with tab_daily:
        st.plotly_chart(plot_daily_summary(result), use_container_width=True)
        st.plotly_chart(plot_monthly_savings(result, tariff_cfg),
                        use_container_width=True)

    # ── TAB: Finance ─────────────────────────────────────────────────
    with tab_finance:
        cf = build_cashflow(summary, fin_cfg)
        npv = cf["Discounted CF ($)"].sum()
        irr_val = compute_irr(cf["Cash Flow ($)"].tolist())
        disc_pb = cf.loc[cf["Cumulative Discounted ($)"] >= 0, "Year"].min() \
            if (cf["Cumulative Discounted ($)"] >= 0).any() else float("inf")
        nom_pb = cf.loc[cf["Cumulative ($)"] >= 0, "Year"].min() \
            if (cf["Cumulative ($)"] >= 0).any() else float("inf")

        mc1, mc2, mc3, mc4, mc5 = st.columns(5)
        mc1.metric("NPV", _fmt_currency(npv))
        mc2.metric("IRR", f"{irr_val*100:.1f}%" if irr_val else "N/A")
        mc3.metric("Nominal Payback", _fmt_years(nom_pb))
        mc4.metric("Discounted Payback", _fmt_years(disc_pb))
        mc5.metric(f"Total Return ({fin_cfg.analysis_years}yr)",
                   _fmt_currency(cf["Cash Flow ($)"].sum()))

        st.divider()
        st.plotly_chart(plot_cashflow(cf), use_container_width=True)

        with st.expander("📋 Detailed Cash-Flow Table", expanded=False):
            fmt_cols = {c: "${:,.2f}" for c in cf.columns if "$" in c}
            fmt_cols.update({"Degradation Factor": "{:.2f}",
                             "Price Escalation": "{:.3f}",
                             "Discount Factor": "{:.4f}"})
            st.dataframe(
                cf.style.format(fmt_cols).map(
                    lambda v: "color: #EF4444"
                    if isinstance(v, (int, float)) and v < 0 else "",
                    subset=[c for c in cf.columns if "$" in c]),
                use_container_width=True, hide_index=True)

        st.divider()
        st.subheader("Assumptions")
        st.caption(
            f"Cash flow starts with the upfront cost (${summary.installed_cost:,.0f}) in year 0. "
            f"Annual net benefit of ${summary.net_annual_benefit:,.2f} includes bill savings "
            f"(${summary.bill_savings:,.2f}), VPP revenue (${summary.vpp_revenue:,.2f}), "
            f"minus fixed O&M and replacement costs (${summary.fixed_om_cost + summary.replacement_cost:,.2f}). "
            f"Adjusted each year for electricity price escalation "
            f"({fin_cfg.electricity_escalation_pct:.1f}%/yr) and battery degradation "
            f"({fin_cfg.battery_degradation_pct_pa:.1f}%/yr linear). "
            f"Discount rate: {fin_cfg.discount_rate_pct:.1f}%."
        )

    # ── TAB: Scenario Comparison ──────────────────────────────────────
    with tab_compare:
        st.subheader("Compare Scenarios")
        st.caption("Each scenario runs a separate simulation. Results are compared side by side.")

        if "scenarios" not in st.session_state:
            st.session_state.scenarios = []

        with st.expander("➕ Add scenarios to compare", expanded=True):
            sc_cols = st.columns(4)
            with sc_cols[0]:
                sc_strategy = st.selectbox("Strategy", list(STRATEGIES.keys()),
                                           key="sc_strategy")
            with sc_cols[1]:
                sc_capacity = st.selectbox("Battery Size (kWh)",
                                           [5.0, 7.0, 10.0, 13.5, 15.0, 20.0],
                                           index=2, key="sc_cap")
            with sc_cols[2]:
                sc_cost = st.number_input("Installed Cost ($)", 2000, 50000, 10000,
                                          500, key="sc_cost")
            with sc_cols[3]:
                if st.button("Add Scenario"):
                    sc_cfg = BatteryConfig(
                        capacity_kwh=sc_capacity,
                        min_soc_pct=float(min_soc),
                        max_soc_pct=float(max_soc),
                        initial_soc_pct=float(initial_soc),
                        charge_rate_kw=sc_capacity / 2.0,
                        discharge_rate_kw=sc_capacity / 2.0,
                        grid_export_limit_kw=grid_export_limit,
                        round_trip_efficiency=efficiency,
                        installed_cost_aud=float(sc_cost),
                        degradation_cost_per_kwh=degrad_cost,
                        rated_cycles=6000,
                        fixed_om_pct_capital=0.025,
                    )
                    _, sc_summary = run_simulation(df, sc_cfg, tariff_cfg,
                                                   sc_strategy, selected_years,
                                                   vpp_events_per_year=vpp_events)
                    st.session_state.scenarios.append(sc_summary)

            if st.button("Clear All Scenarios"):
                st.session_state.scenarios = []

        all_summaries = [summary] + st.session_state.scenarios
        if len(all_summaries) > 1:
            comp_df = pd.DataFrame([{
                "Scenario":              s.label,
                "Net Benefit ($/yr)":    s.net_annual_benefit,
                "Bill Savings ($/yr)":   s.bill_savings,
                "VPP Revenue ($/yr)":    s.vpp_revenue,
                "Fixed O&M ($/yr)":     -s.fixed_om_cost,
                "Replacement ($/yr)":    -s.replacement_cost,
                "Payback (yrs)":         s.simple_payback_years,
                "Self-Sufficiency (%)":  s.self_sufficiency_pct,
                "Self-Consumption (%)":  s.self_consumption_pct,
                "Grid-Charged (%)":      s.grid_charge_pct,
                "Cycles/yr":             s.cycles,
                "Effective $/kWh":       s.effective_value_per_kwh,
            } for s in all_summaries])

            st.dataframe(
                comp_df.style.format({
                    "Net Benefit ($/yr)":   "${:,.2f}",
                    "Bill Savings ($/yr)":  "${:,.2f}",
                    "VPP Revenue ($/yr)":   "${:,.2f}",
                    "Fixed O&M ($/yr)":     "${:,.2f}",
                    "Replacement ($/yr)":   "${:,.2f}",
                    "Payback (yrs)":        "{:.1f}",
                    "Self-Sufficiency (%)": "{:.1f}",
                    "Self-Consumption (%)": "{:.1f}",
                    "Grid-Charged (%)":     "{:.1f}",
                    "Cycles/yr":            "{:.0f}",
                    "Effective $/kWh":      "${:.3f}",
                }).highlight_max(
                    subset=["Net Benefit ($/yr)", "Self-Sufficiency (%)"],
                    color="#dcfce7")
                  .highlight_min(
                    subset=["Payback (yrs)"],
                    color="#dcfce7"),
                use_container_width=True, hide_index=True)

            st.plotly_chart(plot_scenario_comparison(all_summaries),
                            use_container_width=True)
        else:
            st.info("Add at least one scenario above to compare against the current configuration.")

        hist = load_historical_results(hist_csv)
        if not hist.empty:
            with st.expander("📜 Historical simulation results (pre-computed reference)"):
                st.dataframe(hist, use_container_width=True, hide_index=True)

    # ── TAB: Raw Data ────────────────────────────────────────────────
    with tab_data:
        st.subheader("Canonical Dataset")
        st.caption(f"{len(df):,} intervals  ·  "
                   f"{df['timestamp'].min()} → {df['timestamp'].max()}")
        st.dataframe(df.head(200), use_container_width=True, hide_index=True)

        with st.expander("Simulation interval results (first 500 rows)"):
            sim_df = pd.DataFrame({
                "timestamp":           result.timestamps,
                "pv_kwh":              result.pv_kwh,
                "load_kwh":            result.load_kwh,
                "ev_kwh":              result.ev_kwh,
                "soc_kwh":             result.soc_kwh,
                "batt_charge_kwh":     result.battery_charge_kwh,
                "batt_discharge_kwh":  result.battery_discharge_kwh,
                "grid_import_kwh":     result.grid_import_kwh,
                "grid_export_kwh":     result.grid_export_kwh,
                "import_price":        result.import_price,
                "vpp_event":           result.vpp_event,
            })
            st.dataframe(sim_df.head(500), use_container_width=True, hide_index=True)


if __name__ == "__main__":
    main()
