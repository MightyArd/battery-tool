"""
Battery Storage Simulation Tool — Streamlit App  (v2)
=====================================================
Loads real household solar, grid, and EV data from local CSVs, runs a
deterministic interval-by-interval battery simulation, and presents
financial and operational results via interactive Plotly charts.

Data pipeline mirrors the canonical battery_model modules but is
self-contained (no relative imports) so Streamlit can run it standalone.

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
    page_icon="\U0001F50B",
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

DEFAULT_IMPORT_RATE   = 0.28
DEFAULT_EXPORT_RATE   = 0.05
DEFAULT_DAILY_SUPPLY  = 1.05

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


# --- DST neutralisation -------------------------------------------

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


# --- Jemena loaders ------------------------------------------------

_START_TIME_RE = re.compile(r"^\d{1,2}:\d{2}$")


def _load_jemena_split_file(csv_path):
    df = pd.read_csv(csv_path)
    df.columns = [c.strip() for c in df.columns]
    start_time_cols = [c for c in df.columns if _START_TIME_RE.match(c.strip())]
    if len(start_time_cols) != 48:
        raise ValueError(f"Expected 48 half-hour columns in {csv_path}, found {len(start_time_cols)}")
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
    imp = _load_jemena_split_file(import_csv).rename(columns={"kwh_30min": "grid_import_kwh"})
    exp = _load_jemena_split_file(export_csv).rename(columns={"kwh_30min": "grid_export_kwh"})
    merged = imp.merge(exp, on="timestamp", how="outer").fillna(0.0)
    merged = _ensure_monotonic_unique(merged, "timestamp")
    return merged[["timestamp", "grid_import_kwh", "grid_export_kwh"]]


# --- Solar loader --------------------------------------------------

def load_solar_30min(csv_path):
    df = pd.read_csv(csv_path)
    power_col = None
    for c in df.columns:
        if "active power" in c.lower() and "(kw" in c.lower():
            power_col = c
            break
    if power_col is None:
        for c in df.columns:
            if c != "Time" and "(kw" in c.lower():
                power_col = c
                break
    if power_col is None:
        raise ValueError("No kW power column found in Solar CSV")
    ts = pd.to_datetime(df["Time"], dayfirst=True, errors="coerce", format="mixed")
    df = df.copy()
    df["timestamp"] = ts
    df = df.dropna(subset=["timestamp"]).sort_values("timestamp")
    df["timestamp"] = _to_dst_neutral(df["timestamp"])
    power_kw = pd.to_numeric(df[power_col], errors="coerce").fillna(0.0)
    df["pv_kwh"] = power_kw * (5.0 / 60.0)
    df = df.set_index("timestamp")
    solar_30 = df["pv_kwh"].resample("30min").sum().reset_index()
    solar_30.columns = ["timestamp", "pv_kwh"]
    return solar_30


# --- EV loader -----------------------------------------------------

def load_ev_30min(csv_path):
    df = pd.read_csv(csv_path)
    df.columns = [c.strip() for c in df.columns]
    df["start_ts"] = pd.to_datetime(df["Start"], errors="coerce")
    df["end_ts"] = pd.to_datetime(df["End"], errors="coerce")
    df["energy_kwh"] = pd.to_numeric(df["TotalChargedkWh"], errors="coerce").fillna(0.0)
    df = df.dropna(subset=["start_ts", "end_ts"])
    df = df[df["end_ts"] > df["start_ts"]].copy()
    if df.empty:
        return pd.DataFrame(columns=["timestamp", "ev_kwh"])
    start = df["start_ts"].min().floor("30min")
    end = df["end_ts"].max().ceil("30min")
    idx = pd.date_range(start + pd.Timedelta("30min"), end, freq="30min")
    ev = pd.DataFrame({"timestamp": idx, "ev_kwh": 0.0})
    step = pd.Timedelta("30min")
    for row in df.itertuples(index=False):
        s, e, energy = row.start_ts, row.end_ts, float(row.energy_kwh)
        if energy <= 0:
            continue
        first_end = s.floor("30min") + step
        last_end = e.ceil("30min")
        interval_ends = pd.date_range(first_end, last_end, freq="30min")
        if len(interval_ends) == 0:
            continue
        overlaps = []
        for t_end in interval_ends:
            t_start = t_end - step
            ov = max(pd.Timedelta(0), min(t_end, e) - max(t_start, s))
            overlaps.append(ov.total_seconds())
        overlaps = np.array(overlaps, dtype=float)
        total = overlaps.sum()
        if total <= 0:
            continue
        alloc = energy * overlaps / total
        tmp = pd.DataFrame({"timestamp": interval_ends, "alloc": alloc})
        ev = ev.merge(tmp, on="timestamp", how="left")
        ev["ev_kwh"] = ev["ev_kwh"] + ev["alloc"].fillna(0.0)
        ev = ev.drop(columns=["alloc"])
    return _ensure_monotonic_unique(ev, "timestamp")


# --- Canonical merge -----------------------------------------------

def load_canonical_dataset(solar_csv, jemena_imp_csv, jemena_exp_csv, ev_csv):
    grid = load_jemena_30min(jemena_imp_csv, jemena_exp_csv)
    solar = load_solar_30min(solar_csv)
    ev = load_ev_30min(ev_csv) if os.path.exists(ev_csv) else pd.DataFrame(columns=["timestamp", "ev_kwh"])
    df = grid.merge(solar, on="timestamp", how="left")
    df = df.merge(ev, on="timestamp", how="left")
    df["pv_kwh"] = df["pv_kwh"].fillna(0.0)
    df["ev_kwh"] = df["ev_kwh"].fillna(0.0)
    df["household_load_kwh"] = (
        df["grid_import_kwh"] - df["grid_export_kwh"] + df["pv_kwh"]
    ).clip(lower=0.0)
    df["total_load_kwh"] = df["household_load_kwh"] + df["ev_kwh"]
    df["year"] = df["timestamp"].dt.year
    df = df.sort_values("timestamp").reset_index(drop=True)
    return df


def load_historical_results(path):
    if os.path.exists(path):
        return pd.read_csv(path)
    return pd.DataFrame()


# =====================================================================
# BATTERY SIMULATION ENGINE
# =====================================================================

@dataclass
class BatteryConfig:
    capacity_kwh: float = 10.0
    min_soc_pct: float = 10.0
    max_soc_pct: float = 100.0
    initial_soc_pct: float = 10.0
    charge_rate_kw: float = 5.0
    discharge_rate_kw: float = 5.0
    round_trip_efficiency: float = 0.90
    installed_cost_aud: float = 10000.0

    @property
    def min_soc_kwh(self):
        return self.capacity_kwh * self.min_soc_pct / 100.0

    @property
    def max_soc_kwh(self):
        return self.capacity_kwh * self.max_soc_pct / 100.0

    @property
    def initial_soc_kwh(self):
        return self.capacity_kwh * self.initial_soc_pct / 100.0

    @property
    def usable_kwh(self):
        return self.max_soc_kwh - self.min_soc_kwh


@dataclass
class TariffConfig:
    import_rate: float = DEFAULT_IMPORT_RATE
    export_rate: float = DEFAULT_EXPORT_RATE
    daily_supply: float = DEFAULT_DAILY_SUPPLY


@dataclass
class TOUWindows:
    off_peak_start: int = 0
    off_peak_end: int = 6
    peak_start: int = 15
    peak_end: int = 21


@dataclass
class FinanceConfig:
    analysis_years: int = 15
    discount_rate_pct: float = 5.0
    electricity_escalation_pct: float = 3.0
    battery_degradation_pct_pa: float = 2.0
    residual_value_pct: float = 0.0


@dataclass
class SimResult:
    timestamps: np.ndarray
    pv_kwh: np.ndarray
    load_kwh: np.ndarray
    ev_kwh: np.ndarray
    soc_kwh: np.ndarray
    battery_charge_kwh: np.ndarray
    battery_discharge_kwh: np.ndarray
    grid_import_kwh: np.ndarray
    grid_export_kwh: np.ndarray
    baseline_import_kwh: np.ndarray
    baseline_export_kwh: np.ndarray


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
    baseline_cost: float
    battery_cost: float
    annual_saving: float
    simple_payback_years: float
    cycles: float
    self_sufficiency_pct: float
    self_consumption_pct: float


# --- Strategy functions -------------------------------------------

def _self_consumption_strategy(pv, load, soc, cfg, interval_hours, hour, tou):
    net = pv - load
    if net > 0:
        headroom = cfg.max_soc_kwh - soc
        max_charge_kwh = min(net * interval_hours, headroom,
                             cfg.charge_rate_kw * interval_hours)
        return max_charge_kwh / interval_hours if interval_hours > 0 else 0.0
    else:
        deficit_kw = abs(net)
        available = soc - cfg.min_soc_kwh
        max_discharge_kwh = min(deficit_kw * interval_hours, available,
                                cfg.discharge_rate_kw * interval_hours)
        return -(max_discharge_kwh / interval_hours) if interval_hours > 0 else 0.0


def _spot_arbitrage_strategy(pv, load, soc, cfg, interval_hours, hour, tou):
    net = pv - load
    if tou.off_peak_start <= hour < tou.off_peak_end:
        headroom = cfg.max_soc_kwh - soc
        max_charge_kwh = min(headroom, cfg.charge_rate_kw * interval_hours)
        return max_charge_kwh / interval_hours if interval_hours > 0 else 0.0
    elif tou.peak_start <= hour < tou.peak_end:
        available = soc - cfg.min_soc_kwh
        max_discharge_kwh = min(available, cfg.discharge_rate_kw * interval_hours)
        return -(max_discharge_kwh / interval_hours) if interval_hours > 0 else 0.0
    elif net > 0:
        headroom = cfg.max_soc_kwh - soc
        max_charge_kwh = min(net * interval_hours, headroom,
                             cfg.charge_rate_kw * interval_hours)
        return max_charge_kwh / interval_hours if interval_hours > 0 else 0.0
    else:
        return 0.0


def _time_of_use_strategy(pv, load, soc, cfg, interval_hours, hour, tou):
    net = pv - load
    if tou.peak_start <= hour < tou.peak_end:
        if net < 0:
            deficit_kw = abs(net)
            available = soc - cfg.min_soc_kwh
            max_discharge_kwh = min(deficit_kw * interval_hours, available,
                                    cfg.discharge_rate_kw * interval_hours)
            return -(max_discharge_kwh / interval_hours) if interval_hours > 0 else 0.0
        return 0.0
    if net > 0:
        headroom = cfg.max_soc_kwh - soc
        max_charge_kwh = min(net * interval_hours, headroom,
                             cfg.charge_rate_kw * interval_hours)
        return max_charge_kwh / interval_hours if interval_hours > 0 else 0.0
    return 0.0


STRATEGIES = {
    "Self-consumption": _self_consumption_strategy,
    "Spot arbitrage": _spot_arbitrage_strategy,
    "Time-of-use optimised": _time_of_use_strategy,
}


def run_simulation(df, battery, tariff, strategy_name="Self-consumption",
                   years=None, tou=TOUWindows()):
    data = df.copy()
    if years:
        data = data[data["year"].isin(years)].copy()
    data = data.sort_values("timestamp").reset_index(drop=True)

    n = len(data)
    interval_hours = 0.5

    eta_charge = np.sqrt(battery.round_trip_efficiency)
    eta_discharge = np.sqrt(battery.round_trip_efficiency)

    soc = np.zeros(n)
    batt_charge = np.zeros(n)
    batt_discharge = np.zeros(n)
    grid_import = np.zeros(n)
    grid_export = np.zeros(n)

    current_soc = np.clip(battery.initial_soc_kwh,
                          battery.min_soc_kwh, battery.max_soc_kwh)

    pv = data["pv_kwh"].values / interval_hours
    load = data["total_load_kwh"].values / interval_hours
    hours = data["timestamp"].dt.hour.values

    strategy_func = STRATEGIES[strategy_name]

    for i in range(n):
        pv_kw = float(pv[i])
        load_kw = float(load[i])

        power_kw = strategy_func(pv_kw, load_kw, current_soc, battery,
                                 interval_hours, int(hours[i]), tou)

        if power_kw > 0:
            charge_kwh = power_kw * interval_hours
            soc_after = current_soc + charge_kwh * eta_charge
            soc_after = min(soc_after, battery.max_soc_kwh)
            actual_charge = (soc_after - current_soc) / eta_charge
            batt_charge[i] = actual_charge
            current_soc = soc_after
        elif power_kw < 0:
            discharge_kwh = abs(power_kw) * interval_hours
            soc_after = current_soc - discharge_kwh / eta_discharge
            soc_after = max(soc_after, battery.min_soc_kwh)
            actual_discharge = (current_soc - soc_after) * eta_discharge
            batt_discharge[i] = actual_discharge
            current_soc = soc_after

        soc[i] = current_soc

        pv_kwh_i = pv_kw * interval_hours
        load_kwh_i = load_kw * interval_hours
        net_with_batt = pv_kwh_i - load_kwh_i - batt_charge[i] + batt_discharge[i]
        if net_with_batt >= 0:
            grid_export[i] = net_with_batt
        else:
            grid_import[i] = abs(net_with_batt)

    baseline_net = data["pv_kwh"].values - data["total_load_kwh"].values
    baseline_import = np.where(baseline_net < 0, np.abs(baseline_net), 0.0)
    baseline_export = np.where(baseline_net >= 0, baseline_net, 0.0)

    result = SimResult(
        timestamps=data["timestamp"].values,
        pv_kwh=data["pv_kwh"].values,
        load_kwh=data["total_load_kwh"].values,
        ev_kwh=data["ev_kwh"].values,
        soc_kwh=soc,
        battery_charge_kwh=batt_charge,
        battery_discharge_kwh=batt_discharge,
        grid_import_kwh=grid_import,
        grid_export_kwh=grid_export,
        baseline_import_kwh=baseline_import,
        baseline_export_kwh=baseline_export,
    )

    n_years = max(1, len(set(years)) if years else data["year"].nunique())
    total_pv = float(data["pv_kwh"].sum())
    total_load = float(data["total_load_kwh"].sum())
    bl_imp = float(baseline_import.sum())
    bl_exp = float(baseline_export.sum())
    bt_imp = float(grid_import.sum())
    bt_exp = float(grid_export.sum())
    n_days = max(1, (data["timestamp"].max() - data["timestamp"].min()).days)

    baseline_cost = bl_imp * tariff.import_rate - bl_exp * tariff.export_rate + n_days * tariff.daily_supply
    battery_cost = bt_imp * tariff.import_rate - bt_exp * tariff.export_rate + n_days * tariff.daily_supply
    total_saving = baseline_cost - battery_cost
    annual_saving = total_saving / n_years if n_years > 0 else 0.0
    payback = battery.installed_cost_aud / annual_saving if annual_saving > 0 else float("inf")

    total_throughput = float(batt_discharge.sum())
    cycles = total_throughput / battery.usable_kwh if battery.usable_kwh > 0 else 0.0
    self_suff = (1 - bt_imp / total_load) * 100 if total_load > 0 else 0.0
    self_cons = (1 - bt_exp / total_pv) * 100 if total_pv > 0 else 0.0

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
        baseline_cost=baseline_cost / n_years,
        battery_cost=battery_cost / n_years,
        annual_saving=annual_saving,
        simple_payback_years=payback,
        cycles=cycles / n_years,
        self_sufficiency_pct=self_suff,
        self_consumption_pct=self_cons,
    )
    return result, summary


# =====================================================================
# CASH-FLOW / NPV MODEL
# =====================================================================

def build_cashflow(summary, fin):
    rows = []
    cumulative = -summary.installed_cost
    disc_rate = fin.discount_rate_pct / 100.0
    elec_esc = fin.electricity_escalation_pct / 100.0
    degrade = fin.battery_degradation_pct_pa / 100.0

    for yr in range(0, fin.analysis_years + 1):
        if yr == 0:
            rows.append({
                "Year": 0,
                "Saving ($)": 0.0,
                "Degradation Factor": 1.0,
                "Price Escalation": 1.0,
                "Adjusted Saving ($)": 0.0,
                "Residual ($)": 0.0,
                "Cash Flow ($)": -summary.installed_cost,
                "Cumulative ($)": cumulative,
                "Discount Factor": 1.0,
                "Discounted CF ($)": -summary.installed_cost,
            })
            continue

        degradation_factor = max(0.0, 1.0 - degrade * yr)
        price_factor = (1.0 + elec_esc) ** yr
        adjusted_saving = summary.annual_saving * degradation_factor * price_factor

        residual = 0.0
        if yr == fin.analysis_years:
            residual = summary.installed_cost * (fin.residual_value_pct / 100.0)

        cash_flow = adjusted_saving + residual
        cumulative += cash_flow
        discount_factor = 1.0 / ((1.0 + disc_rate) ** yr)
        discounted = cash_flow * discount_factor

        rows.append({
            "Year": yr,
            "Saving ($)": summary.annual_saving,
            "Degradation Factor": degradation_factor,
            "Price Escalation": price_factor,
            "Adjusted Saving ($)": adjusted_saving,
            "Residual ($)": residual,
            "Cash Flow ($)": cash_flow,
            "Cumulative ($)": cumulative,
            "Discount Factor": discount_factor,
            "Discounted CF ($)": discounted,
        })

    cf = pd.DataFrame(rows)
    cf["Cumulative Discounted ($)"] = cf["Discounted CF ($)"].cumsum()
    return cf


def compute_irr(cashflows, max_iter=200, tol=1e-6):
    if not cashflows or all(c == 0 for c in cashflows):
        return None
    r = 0.10
    for _ in range(max_iter):
        npv = sum(c / (1 + r) ** t for t, c in enumerate(cashflows))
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

def plot_energy_profile(result, start_date, end_date):
    ts = pd.to_datetime(result.timestamps)
    mask = (ts >= pd.Timestamp(start_date)) & (ts <= pd.Timestamp(end_date) + pd.Timedelta(days=1))

    fig = make_subplots(
        rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.06,
        subplot_titles=("Energy Flows (kWh per interval)", "Grid Import / Export",
                        "Battery State of Charge"),
        row_heights=[0.4, 0.3, 0.3],
    )

    fig.add_trace(go.Scatter(
        x=ts[mask], y=result.load_kwh[mask], name="Total Load",
        line=dict(color=COLOURS["load"], width=1), fill="tozeroy",
        fillcolor="rgba(59,130,246,0.15)",
    ), row=1, col=1)
    fig.add_trace(go.Scatter(
        x=ts[mask], y=result.pv_kwh[mask], name="PV Generation",
        line=dict(color=COLOURS["solar"], width=1.5),
    ), row=1, col=1)
    if result.ev_kwh[mask].sum() > 0:
        fig.add_trace(go.Scatter(
            x=ts[mask], y=result.ev_kwh[mask], name="EV Charging",
            line=dict(color=COLOURS["ev"], width=1, dash="dot"),
        ), row=1, col=1)

    fig.add_trace(go.Scatter(
        x=ts[mask], y=result.grid_import_kwh[mask], name="Grid Import (w/ battery)",
        line=dict(color=COLOURS["import"], width=1), fill="tozeroy",
        fillcolor="rgba(239,68,68,0.12)",
    ), row=2, col=1)
    fig.add_trace(go.Scatter(
        x=ts[mask], y=-result.grid_export_kwh[mask], name="Grid Export (w/ battery)",
        line=dict(color=COLOURS["export"], width=1), fill="tozeroy",
        fillcolor="rgba(16,185,129,0.12)",
    ), row=2, col=1)
    fig.add_trace(go.Scatter(
        x=ts[mask], y=result.baseline_import_kwh[mask], name="Baseline Import",
        line=dict(color=COLOURS["baseline"], width=1, dash="dash"),
    ), row=2, col=1)

    fig.add_trace(go.Scatter(
        x=ts[mask], y=result.soc_kwh[mask], name="Battery SoC",
        line=dict(color=COLOURS["soc"], width=2), fill="tozeroy",
        fillcolor="rgba(99,102,241,0.18)",
    ), row=3, col=1)

    fig.update_layout(
        height=750, template="plotly_white", legend=dict(orientation="h", y=-0.08),
        margin=dict(t=40, b=60),
    )
    fig.update_yaxes(title_text="kWh", row=1, col=1)
    fig.update_yaxes(title_text="kWh", row=2, col=1)
    fig.update_yaxes(title_text="kWh", row=3, col=1)
    return fig


def plot_daily_summary(result):
    ts = pd.Series(pd.to_datetime(result.timestamps))
    daily = pd.DataFrame({
        "date": ts.dt.date,
        "pv": result.pv_kwh,
        "load": result.load_kwh,
        "import": result.grid_import_kwh,
        "export": result.grid_export_kwh,
        "bl_import": result.baseline_import_kwh,
    }).groupby("date").sum().reset_index()

    fig = go.Figure()
    fig.add_trace(go.Bar(x=daily["date"], y=daily["pv"], name="PV Generation",
                         marker_color=COLOURS["solar"], opacity=0.8))
    fig.add_trace(go.Bar(x=daily["date"], y=daily["load"], name="Load",
                         marker_color=COLOURS["load"], opacity=0.8))
    fig.add_trace(go.Scatter(x=daily["date"], y=daily["import"],
                             name="Grid Import (w/ battery)",
                             line=dict(color=COLOURS["import"], width=2)))
    fig.add_trace(go.Scatter(x=daily["date"], y=daily["bl_import"],
                             name="Baseline Import",
                             line=dict(color=COLOURS["baseline"], width=2, dash="dash")))

    fig.update_layout(
        barmode="group", height=400, template="plotly_white",
        title="Daily Energy Totals", yaxis_title="kWh",
        legend=dict(orientation="h", y=-0.15),
    )
    return fig


def plot_monthly_savings(result, tariff):
    ts = pd.Series(pd.to_datetime(result.timestamps))
    monthly = pd.DataFrame({
        "month": ts.dt.to_period("M").astype(str),
        "bl_import": result.baseline_import_kwh,
        "bl_export": result.baseline_export_kwh,
        "bt_import": result.grid_import_kwh,
        "bt_export": result.grid_export_kwh,
    }).groupby("month").sum().reset_index()

    monthly["baseline_cost"] = monthly["bl_import"] * tariff.import_rate - monthly["bl_export"] * tariff.export_rate
    monthly["battery_cost"] = monthly["bt_import"] * tariff.import_rate - monthly["bt_export"] * tariff.export_rate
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
        title="Monthly Electricity Cost & Savings",
        yaxis_title="Cost ($)",
        yaxis2=dict(title="Saving ($)", overlaying="y", side="right"),
        legend=dict(orientation="h", y=-0.2),
    )
    return fig


def plot_cashflow(cf):
    fig = make_subplots(
        rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.12,
        subplot_titles=("Annual Cash Flow", "Cumulative Position"),
        row_heights=[0.45, 0.55],
    )

    fig.add_trace(go.Bar(
        x=cf["Year"], y=cf["Cash Flow ($)"], name="Nominal Cash Flow",
        marker_color=[COLOURS["import"] if v < 0 else COLOURS["saving"]
                      for v in cf["Cash Flow ($)"]],
        showlegend=True,
    ), row=1, col=1)

    fig.add_trace(go.Scatter(
        x=cf["Year"], y=cf["Cumulative ($)"], name="Cumulative (nominal)",
        line=dict(color=COLOURS["saving"], width=3),
    ), row=2, col=1)
    fig.add_trace(go.Scatter(
        x=cf["Year"], y=cf["Cumulative Discounted ($)"],
        name="Cumulative (discounted)",
        line=dict(color=COLOURS["npv"], width=3, dash="dash"),
    ), row=2, col=1)

    fig.add_hline(y=0, line_dash="dot", line_color="grey", row=2, col=1)

    fig.update_layout(
        height=550, template="plotly_white",
        legend=dict(orientation="h", y=-0.1),
        margin=dict(t=40, b=60),
    )
    fig.update_yaxes(title_text="$", row=1, col=1)
    fig.update_yaxes(title_text="$", row=2, col=1)
    fig.update_xaxes(title_text="Year", row=2, col=1)
    return fig


def plot_scenario_comparison(summaries):
    labels = [s.label for s in summaries]
    fig = make_subplots(
        rows=2, cols=2, subplot_titles=(
            "Annual Saving ($)", "Simple Payback (years)",
            "Self-Sufficiency (%)", "Battery Cycles / year"
        ),
        vertical_spacing=0.18, horizontal_spacing=0.12,
    )
    fig.add_trace(go.Bar(x=labels, y=[s.annual_saving for s in summaries],
                         marker_color=COLOURS["saving"], showlegend=False), row=1, col=1)
    fig.add_trace(go.Bar(x=labels, y=[min(s.simple_payback_years, 50) for s in summaries],
                         marker_color=COLOURS["import"], showlegend=False), row=1, col=2)
    fig.add_trace(go.Bar(x=labels, y=[s.self_sufficiency_pct for s in summaries],
                         marker_color=COLOURS["battery"], showlegend=False), row=2, col=1)
    fig.add_trace(go.Bar(x=labels, y=[s.cycles for s in summaries],
                         marker_color=COLOURS["soc"], showlegend=False), row=2, col=2)

    fig.update_layout(height=550, template="plotly_white", margin=dict(t=40))
    return fig


# =====================================================================
# STREAMLIT UI
# =====================================================================

def _fmt_currency(val):
    return f"${val:,.2f}"

def _fmt_years(val):
    return "99+ yrs" if val >= 99 else f"{val:.1f} yrs"


def main():
    st.title("\U0001F50B Battery Storage Simulator")
    st.caption("Deterministic interval simulation using real household solar, grid & EV data")

    # -- Sidebar ---------------------------------------------------
    with st.sidebar:

        # --- Data files ---
        with st.expander("\U0001F4C2 Data Files", expanded=False):
            data_dir = st.text_input("Data directory", value=_DEFAULT_DATA_DIR,
                                     help="Base folder containing CSVs")
            solar_file = st.text_input("Solar CSV filename", value="Solar_data.csv")
            jemena_imp_file = st.text_input("Jemena Import CSV", value="Jemena_import.csv")
            jemena_exp_file = st.text_input("Jemena Export CSV", value="Jemena_export.csv")
            ev_file = st.text_input("EV Transactions CSV",
                                    value="EV_charger_transactions.csv")
            hist_file = st.text_input("Historical Results CSV",
                                      value="historical_simulation_results.csv")

        solar_csv = os.path.join(data_dir, solar_file)
        jemena_imp_csv = os.path.join(data_dir, jemena_imp_file)
        jemena_exp_csv = os.path.join(data_dir, jemena_exp_file)
        ev_csv = os.path.join(data_dir, ev_file)
        hist_csv = os.path.join(data_dir, hist_file)

        # --- Battery ---
        st.header("\u2699\uFE0F Battery")
        capacity = st.slider("Capacity (kWh)", 3.0, 30.0, 10.0, 0.5)
        charge_rate = st.slider("Max Charge Rate (kW)", 1.0, 15.0, 5.0, 0.5)
        discharge_rate = st.slider("Max Discharge Rate (kW)", 1.0, 15.0, 5.0, 0.5)
        min_soc = st.slider("Min SoC (%)", 0, 30, 10, 5)
        max_soc = st.slider("Max SoC (%)", 70, 100, 100, 5)
        initial_soc = st.slider("Initial SoC (%)", 0, 100, min_soc, 5,
                                help="SoC at simulation start")
        efficiency = st.slider("Round-trip Efficiency (%)", 70, 98, 90, 1) / 100.0

        # --- Tariff / Costs ---
        st.header("\U0001F4B0 Tariff & Costs")
        installed_cost = st.number_input("Installed Cost ($)", 2000, 50000, 10000, 500)
        import_rate = st.number_input("Import Rate ($/kWh)", 0.10, 0.60,
                                      DEFAULT_IMPORT_RATE, 0.01, format="%.2f")
        export_rate = st.number_input("Feed-in Tariff ($/kWh)", 0.00, 0.20,
                                      DEFAULT_EXPORT_RATE, 0.01, format="%.2f")
        daily_supply = st.number_input("Daily Supply Charge ($/day)", 0.00, 3.00,
                                       DEFAULT_DAILY_SUPPLY, 0.05, format="%.2f")

        # --- Strategy & TOU windows ---
        st.header("\U0001F4CB Strategy")
        strategy = st.selectbox("Strategy", list(STRATEGIES.keys()))

        with st.expander("\u23F0 TOU / Arbitrage Windows", expanded=False):
            st.caption("Hours use 24h format. Only affects Spot arbitrage and TOU strategies.")
            off_peak_start = st.number_input("Off-peak charge start (hour)", 0, 23, 0)
            off_peak_end = st.number_input("Off-peak charge end (hour)", 1, 24, 6)
            peak_start = st.number_input("Peak discharge start (hour)", 0, 23, 15)
            peak_end = st.number_input("Peak discharge end (hour)", 1, 24, 21)

        # --- Finance ---
        st.header("\U0001F4C8 Finance")
        with st.expander("Cash-flow assumptions", expanded=False):
            analysis_years = st.slider("Analysis period (years)", 5, 30, 15, 1)
            discount_rate = st.number_input("Discount rate (%)", 0.0, 15.0, 5.0, 0.5,
                                            format="%.1f")
            elec_escalation = st.number_input("Electricity escalation (%/yr)", 0.0, 10.0,
                                              3.0, 0.5, format="%.1f")
            degradation = st.number_input("Battery degradation (%/yr)", 0.0, 5.0, 2.0,
                                          0.5, format="%.1f")
            residual_pct = st.number_input("Residual value (% of cost)", 0.0, 50.0, 0.0,
                                           5.0, format="%.0f")

        # --- Period ---
        st.header("\U0001F4C5 Period")

    # -- Validate files --------------------------------------------
    missing = []
    for label, path in [("Solar", solar_csv), ("Jemena Import", jemena_imp_csv),
                        ("Jemena Export", jemena_exp_csv)]:
        if not os.path.exists(path):
            missing.append(f"{label}: `{path}`")
    if missing:
        st.error("**Required data files not found.** Update paths in the "
                 "'Data Files' section of the sidebar.\n\n"
                 + "\n".join(f"- {m}" for m in missing))
        st.stop()

    # -- Load data -------------------------------------------------
    @st.cache_data(show_spinner="Loading and merging data\u2026")
    def _load(s, ji, je, ev):
        return load_canonical_dataset(s, ji, je, ev)

    df = _load(solar_csv, jemena_imp_csv, jemena_exp_csv, ev_csv)
    available_years = sorted(df["year"].unique())

    with st.sidebar:
        selected_years = st.multiselect("Years to simulate", available_years,
                                        default=available_years)

    if not selected_years:
        st.warning("Select at least one year to simulate.")
        st.stop()

    # -- Build configs ---------------------------------------------
    battery_cfg = BatteryConfig(
        capacity_kwh=capacity,
        min_soc_pct=float(min_soc),
        max_soc_pct=float(max_soc),
        initial_soc_pct=float(initial_soc),
        charge_rate_kw=charge_rate,
        discharge_rate_kw=discharge_rate,
        round_trip_efficiency=efficiency,
        installed_cost_aud=float(installed_cost),
    )
    tariff_cfg = TariffConfig(
        import_rate=import_rate,
        export_rate=export_rate,
        daily_supply=daily_supply,
    )
    tou_cfg = TOUWindows(
        off_peak_start=int(off_peak_start),
        off_peak_end=int(off_peak_end),
        peak_start=int(peak_start),
        peak_end=int(peak_end),
    )
    fin_cfg = FinanceConfig(
        analysis_years=analysis_years,
        discount_rate_pct=discount_rate,
        electricity_escalation_pct=elec_escalation,
        battery_degradation_pct_pa=degradation,
        residual_value_pct=residual_pct,
    )

    # -- Run Simulation --------------------------------------------
    result, summary = run_simulation(df, battery_cfg, tariff_cfg, strategy,
                                     selected_years, tou_cfg)

    # -- Tabs ------------------------------------------------------
    tab_summary, tab_charts, tab_daily, tab_finance, tab_compare, tab_data = st.tabs([
        "\U0001F4CA Summary", "\U0001F4C8 Time Series", "\U0001F4C5 Daily / Monthly",
        "\U0001F4B5 Finance & Cash Flow", "\u2696\uFE0F Scenario Comparison",
        "\U0001F5C3\uFE0F Raw Data",
    ])

    # -- TAB: Summary ----------------------------------------------
    with tab_summary:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Annual Saving", _fmt_currency(summary.annual_saving))
        c2.metric("Simple Payback", _fmt_years(summary.simple_payback_years))
        c3.metric("Self-Sufficiency", f"{summary.self_sufficiency_pct:.1f}%")
        c4.metric("Cycles / Year", f"{summary.cycles:.0f}")

        st.divider()
        col_l, col_r = st.columns(2)

        with col_l:
            st.subheader("Energy Balance (annual avg)")
            energy_data = {
                "Metric": ["PV Generation", "Total Load", "Baseline Import",
                           "Battery Import", "Baseline Export", "Battery Export"],
                "kWh": [summary.total_pv_kwh, summary.total_load_kwh,
                        summary.baseline_import_kwh, summary.battery_import_kwh,
                        summary.baseline_export_kwh, summary.battery_export_kwh],
            }
            st.dataframe(pd.DataFrame(energy_data).style.format({"kWh": "{:,.1f}"}),
                         use_container_width=True, hide_index=True)

        with col_r:
            st.subheader("Financial (annual avg)")
            fin_data = {
                "Metric": ["Baseline Electricity Cost", "With Battery",
                           "Annual Saving", "Installed Cost", "Self-Consumption"],
                "Value": [
                    _fmt_currency(summary.baseline_cost),
                    _fmt_currency(summary.battery_cost),
                    _fmt_currency(summary.annual_saving),
                    _fmt_currency(summary.installed_cost),
                    f"{summary.self_consumption_pct:.1f}%",
                ],
            }
            st.dataframe(pd.DataFrame(fin_data), use_container_width=True, hide_index=True)

    # -- TAB: Time Series Charts -----------------------------------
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

    # -- TAB: Daily / Monthly --------------------------------------
    with tab_daily:
        st.plotly_chart(plot_daily_summary(result), use_container_width=True)
        st.plotly_chart(plot_monthly_savings(result, tariff_cfg),
                        use_container_width=True)

    # -- TAB: Finance & Cash Flow ----------------------------------
    with tab_finance:
        cf = build_cashflow(summary, fin_cfg)

        npv = cf["Discounted CF ($)"].sum()
        irr_val = compute_irr(cf["Cash Flow ($)"].tolist())
        disc_pb_mask = cf["Cumulative Discounted ($)"] >= 0
        disc_payback = cf.loc[disc_pb_mask, "Year"].min() if disc_pb_mask.any() else float("inf")
        nom_pb_mask = cf["Cumulative ($)"] >= 0
        nominal_payback = cf.loc[nom_pb_mask, "Year"].min() if nom_pb_mask.any() else float("inf")
        total_nominal_return = cf["Cash Flow ($)"].sum()

        mc1, mc2, mc3, mc4, mc5 = st.columns(5)
        mc1.metric("NPV", _fmt_currency(npv))
        mc2.metric("IRR", f"{irr_val * 100:.1f}%" if irr_val is not None else "N/A")
        mc3.metric("Nominal Payback", _fmt_years(nominal_payback))
        mc4.metric("Discounted Payback", _fmt_years(disc_payback))
        mc5.metric(f"Total Return ({fin_cfg.analysis_years}yr)",
                   _fmt_currency(total_nominal_return))

        st.divider()
        st.plotly_chart(plot_cashflow(cf), use_container_width=True)

        with st.expander("\U0001F4CB Detailed Cash-Flow Table", expanded=False):
            display_cf = cf.copy()
            fmt_cols = {c: "${:,.2f}" for c in display_cf.columns if "$" in c}
            fmt_cols["Degradation Factor"] = "{:.2f}"
            fmt_cols["Price Escalation"] = "{:.3f}"
            fmt_cols["Discount Factor"] = "{:.4f}"
            st.dataframe(
                display_cf.style.format(fmt_cols)
                .applymap(lambda v: "color: #EF4444" if isinstance(v, (int, float)) and v < 0 else "",
                          subset=[c for c in display_cf.columns if "$" in c]),
                use_container_width=True, hide_index=True,
            )

        st.divider()
        st.subheader("Assumptions")
        assumptions = (
            f"The cash-flow model starts with the upfront battery cost "
            f"(${summary.installed_cost:,.0f}) in year 0. "
            f"Annual savings of ${summary.annual_saving:,.0f} are adjusted each year for "
            f"electricity price escalation ({fin_cfg.electricity_escalation_pct:.1f}%/yr) "
            f"and battery capacity degradation ({fin_cfg.battery_degradation_pct_pa:.1f}%/yr linear). "
            f"The discount rate is {fin_cfg.discount_rate_pct:.1f}%. "
        )
        if fin_cfg.residual_value_pct > 0:
            assumptions += (
                f"A residual value of {fin_cfg.residual_value_pct:.0f}% of installed cost "
                f"(${summary.installed_cost * fin_cfg.residual_value_pct / 100:,.0f}) "
                f"is added in the final year. "
            )
        assumptions += (
            "Savings are derived from the simulation's measured reduction in grid import "
            "and increased self-consumption. No government rebates or VPP revenue are included."
        )
        st.caption(assumptions)

    # -- TAB: Scenario Comparison ----------------------------------
    with tab_compare:
        st.subheader("Compare Scenarios")
        st.caption("Configure scenarios below. Each runs a separate simulation "
                   "and results are compared side by side.")

        if "scenarios" not in st.session_state:
            st.session_state.scenarios = []

        with st.expander("\u2795 Add scenarios to compare", expanded=True):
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
                        charge_rate_kw=charge_rate,
                        discharge_rate_kw=discharge_rate,
                        round_trip_efficiency=efficiency,
                        installed_cost_aud=float(sc_cost),
                    )
                    _, sc_summary = run_simulation(df, sc_cfg, tariff_cfg, sc_strategy,
                                                    selected_years, tou_cfg)
                    st.session_state.scenarios.append(sc_summary)

            if st.button("Clear All Scenarios"):
                st.session_state.scenarios = []

        all_summaries = [summary] + st.session_state.scenarios
        if len(all_summaries) > 1:
            comp_df = pd.DataFrame([{
                "Scenario": s.label,
                "Annual Saving ($)": s.annual_saving,
                "Payback (yrs)": s.simple_payback_years,
                "Self-Sufficiency (%)": s.self_sufficiency_pct,
                "Self-Consumption (%)": s.self_consumption_pct,
                "Cycles/yr": s.cycles,
                "Grid Import (kWh/yr)": s.battery_import_kwh,
                "Grid Export (kWh/yr)": s.battery_export_kwh,
            } for s in all_summaries])

            st.dataframe(
                comp_df.style.format({
                    "Annual Saving ($)": "${:,.2f}",
                    "Payback (yrs)": "{:.1f}",
                    "Self-Sufficiency (%)": "{:.1f}",
                    "Self-Consumption (%)": "{:.1f}",
                    "Cycles/yr": "{:.0f}",
                    "Grid Import (kWh/yr)": "{:,.1f}",
                    "Grid Export (kWh/yr)": "{:,.1f}",
                }).highlight_max(subset=["Annual Saving ($)", "Self-Sufficiency (%)"],
                                 color="#dcfce7")
                  .highlight_min(subset=["Payback (yrs)", "Grid Import (kWh/yr)"],
                                 color="#dcfce7"),
                use_container_width=True, hide_index=True,
            )
            st.plotly_chart(plot_scenario_comparison(all_summaries),
                            use_container_width=True)
        else:
            st.info("Add at least one scenario above to compare against "
                    "the current configuration.")

        hist = load_historical_results(hist_csv)
        if not hist.empty:
            with st.expander("\U0001F4DC Historical simulation results (pre-computed reference)"):
                st.dataframe(hist, use_container_width=True, hide_index=True)

    # -- TAB: Raw Data ---------------------------------------------
    with tab_data:
        st.subheader("Canonical 30-minute Dataset")
        st.caption(f"{len(df):,} intervals  \u00b7  "
                   f"{df['timestamp'].min()} \u2192 {df['timestamp'].max()}")
        st.dataframe(df.head(200), use_container_width=True, hide_index=True)

        with st.expander("Simulation interval results (first 500 rows)"):
            sim_df = pd.DataFrame({
                "timestamp": result.timestamps,
                "pv_kwh": result.pv_kwh,
                "load_kwh": result.load_kwh,
                "ev_kwh": result.ev_kwh,
                "soc_kwh": result.soc_kwh,
                "batt_charge_kwh": result.battery_charge_kwh,
                "batt_discharge_kwh": result.battery_discharge_kwh,
                "grid_import_kwh": result.grid_import_kwh,
                "grid_export_kwh": result.grid_export_kwh,
            })
            st.dataframe(sim_df.head(500), use_container_width=True, hide_index=True)


if __name__ == "__main__":
    main()