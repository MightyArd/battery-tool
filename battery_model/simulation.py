"""
simulation.py
-------------
Deterministic interval-by-interval battery simulation engine.

Entry point:
    results = run_simulation(data, config, strategy, ev_scheduler)

Returns a DataFrame with one row per 5-minute interval containing full
energy accounting, cashflows, and battery state.

Energy accounting model
-----------------------
All energy values are in kWh over the interval (dt = 1/12 hour).

The simulation resolves each interval as follows:

1.  Get EV load for this interval from the EVScheduler.
2.  Compute total load = non_ev_load + ev_kwh.
3.  Ask the Strategy for desired battery power (kW).
4.  Resolve physical constraints:
      a. Clamp to power limits (max charge/discharge kW).
      b. Clamp to SOC limits (can't charge above max, can't go below min).
      c. Apply one-way efficiency to determine actual energy flows.
5.  Compute grid flows via energy balance:
      grid_import = max(0, load + charge_consumed - pv - discharge_delivered)
      grid_export = max(0, pv + discharge_delivered - load - charge_consumed)
6.  Compute costs/revenues for this interval.
7.  Update SOC.

Efficiency convention:
    charge_consumed_kwh = batt_charge_kwh / charge_efficiency
    discharge_delivered_kwh = batt_discharge_kwh * discharge_efficiency
    (charge_efficiency == discharge_efficiency == sqrt(roundtrip_efficiency))

VPP revenue:
    Recorded separately from bill savings.  event_payment_per_kwh is
    applied to discharge_delivered_kwh during event intervals only.

Degradation cost:
    Calculated per interval for record-keeping, but not used in financial
    KPIs. The per-kWh cost is used only in dispatch decisions to prevent
    uneconomic cycling. Financial degradation costs are modeled as fixed
    O&M (NREL approach) and finite battery life (replacement cost) in
    evaluation.py.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Set
import numpy as np
import pandas as pd

from .config import SimulationConfig, BatteryConfig, TariffConfig, VPPConfig
from .strategies import Strategy
from .ev_scheduler import EVScheduler


# ---------------------------------------------------------------------------
# Per-interval result record
# ---------------------------------------------------------------------------

@dataclass
class IntervalResult:
    timestamp: pd.Timestamp
    soc_start_kwh: float         # SOC at interval start
    soc_end_kwh: float           # SOC at interval end
    pv_kwh: float                # PV generation (from data)
    load_non_ev_kwh: float       # Non-EV household load (from data)
    ev_kwh: float                # EV load (from EV scheduler)
    load_total_kwh: float        # Total load = non_ev + ev
    batt_charge_kwh: float       # Energy stored in battery (into battery)
    batt_discharge_kwh: float    # Energy drawn from battery (out of battery)
    charge_consumed_kwh: float   # Actual energy consumed from bus to charge
    discharge_delivered_kwh: float # Actual energy delivered to bus from discharge
    grid_import_kwh: float       # Energy drawn from grid
    grid_export_kwh: float       # Energy exported to grid
    import_price: float          # $/kWh import tariff this interval
    export_price: float          # $/kWh feed-in tariff this interval
    spot_price: float            # $/kWh wholesale spot (NaN if unavailable)
    import_cost: float           # Cost of grid import ($)
    export_revenue: float        # Revenue from export ($)
    vpp_event: bool              # True if interval is a VPP event
    vpp_revenue: float           # VPP event payment ($)
    degradation_cost: float      # Throughput degradation cost ($)
    pv_curtailed_kwh: float      # PV generation curtailed by export cap (kWh)


# ---------------------------------------------------------------------------
# VPP event schedule generator
# ---------------------------------------------------------------------------

def generate_vpp_events(
    timestamps: pd.DatetimeIndex,
    tariff: TariffConfig,
    vpp: VPPConfig,
) -> tuple[Set[pd.Timestamp], Set[pd.Timestamp]]:
    """Generate a reproducible set of VPP event and pre-event buffer timestamps.

    Events are distributed across peak windows throughout the year.
    Returns (event_timestamps, buffer_timestamps).

    Parameters
    ----------
    timestamps : pd.DatetimeIndex
        All interval timestamps in the simulation period.
    tariff : TariffConfig
        Used to identify peak windows for event placement.
    vpp : VPPConfig
        Event count, duration, buffer parameters, and random seed.
    """
    rng = np.random.default_rng(vpp.random_seed)

    # Find all peak-window interval starts (candidates for event placement)
    peak_mask = pd.Series(timestamps).apply(tariff.is_peak)
    peak_ts = timestamps[peak_mask.values]

    if len(peak_ts) == 0:
        return set(), set()

    intervals_per_event = vpp.event_duration_minutes // 5
    buffer_intervals = vpp.availability_buffer_minutes // 5
    total_intervals = intervals_per_event + buffer_intervals

    # Choose event start indices — spaced to avoid overlap
    # Work in peak-window interval space
    n_events = min(vpp.events_per_year, len(peak_ts) // total_intervals)

    # Divide the peak intervals into n_events blocks, pick one start per block
    blocks = np.array_split(np.arange(len(peak_ts)), n_events)
    event_start_indices = [rng.choice(b) for b in blocks if len(b) >= total_intervals]

    event_ts: Set[pd.Timestamp] = set()
    buffer_ts: Set[pd.Timestamp] = set()

    ts_lookup = pd.Series(range(len(timestamps)), index=timestamps)

    for idx in event_start_indices:
        event_start_peak = peak_ts[idx]
        # Find this timestamp in the main index
        if event_start_peak not in ts_lookup.index:
            continue

        main_idx = ts_lookup[event_start_peak]

        # Buffer: buffer_intervals before event
        buf_start = max(0, main_idx - buffer_intervals)
        for i in range(buf_start, main_idx):
            buffer_ts.add(timestamps[i])

        # Event: intervals_per_event from event start
        ev_end = min(main_idx + intervals_per_event, len(timestamps))
        for i in range(main_idx, ev_end):
            event_ts.add(timestamps[i])

    return event_ts, buffer_ts


# ---------------------------------------------------------------------------
# Core simulation
# ---------------------------------------------------------------------------

def run_simulation(
    data: pd.DataFrame,
    config: SimulationConfig,
    strategy: Strategy,
    ev_scheduler: EVScheduler,
    initial_soc_fraction: float = 0.50,
    event_timestamps: Optional[Set[pd.Timestamp]] = None,
) -> pd.DataFrame:
    """Run the interval-by-interval simulation.

    Parameters
    ----------
    data : pd.DataFrame
        Canonical 5-minute dataset.  Required columns:
            timestamp, pv_generation_kwh, load_non_ev_kwh
        Optional columns (used where present):
            spot_price_kwh, grid_import_kwh, grid_export_kwh
    config : SimulationConfig
        Battery hardware and tariff configuration.
    strategy : Strategy
        Dispatch strategy instance.
    ev_scheduler : EVScheduler
        Scenario-specific EV scheduler.
    initial_soc_fraction : float
        SOC at the start of the simulation as a fraction of capacity.
    event_timestamps : set of pd.Timestamp, optional
        VPP event intervals for revenue recording.

    Returns
    -------
    pd.DataFrame
        One row per interval; columns correspond to IntervalResult fields.
    """
    batt = config.battery
    tariff = config.tariff
    vpp = config.vpp
    dt = config.dt_hours

    df = data.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.sort_values("timestamp").reset_index(drop=True)

    # Resolve column names defensively
    pv_col = "pv_generation_kwh" if "pv_generation_kwh" in df.columns else None
    non_ev_col = (
        "load_non_ev_kwh" if "load_non_ev_kwh" in df.columns
        else "non_ev_kwh" if "non_ev_kwh" in df.columns
        else None
    )
    spot_col = "spot_price_kwh" if "spot_price_kwh" in df.columns else None

    if pv_col is None:
        import warnings
        warnings.warn(
            "No pv_generation_kwh column found in dataset.  "
            "PV is assumed zero — self-consumption scenarios will be unrealistic.  "
            "Re-run build_typical_year with pv_kwh included.",
            UserWarning,
            stacklevel=2,
        )

    if non_ev_col is None:
        raise ValueError(
            "Dataset must contain load_non_ev_kwh or non_ev_kwh column."
        )

    event_ts_set = event_timestamps or set()

    # Initial SOC
    soc = batt.min_soc_kwh + (batt.max_soc_kwh - batt.min_soc_kwh) * initial_soc_fraction
    soc = float(np.clip(soc, batt.min_soc_kwh, batt.max_soc_kwh))

    results: list[dict] = []

    for row in df.itertuples(index=False):
        ts = row.timestamp
        pv = float(getattr(row, pv_col, 0.0)) if pv_col else 0.0
        non_ev_load = float(getattr(row, non_ev_col))
        spot = float(getattr(row, spot_col)) if spot_col else float("nan")

        # --- EV load from scheduler ---
        ev = ev_scheduler.get_ev_kwh(ts)
        total_load = non_ev_load + ev

        # --- Tariff prices ---
        import_price = tariff.tou_import_price(ts) if config.scenario == "tou" else tariff.flat_import_rate
        export_price = tariff.feed_in_tariff
        # Wholesale: import settles at spot + retailer margin; export at bare spot.
        # tariff.wholesale_margin_per_kwh captures network/metering charges
        # passed through by plans like Amber Electric on top of the raw RRP.
        if config.scenario == "wholesale" and not np.isnan(spot):
            import_price_effective = spot + tariff.wholesale_margin_per_kwh
            export_price_effective = spot
        else:
            import_price_effective = import_price
            export_price_effective = export_price

        # --- Strategy context ---
        context = {
            "soc_kwh":      soc,
            "pv_kwh":       pv,
            "load_kwh":     total_load,
            "timestamp":    ts,
            "import_price": import_price_effective,
            "export_price": export_price_effective,
            "spot_price":   spot,
            "battery":      batt,
            "tariff":       tariff,
            "dt_hours":     dt,
        }

        desired_kw = strategy.decide(context)

        # --- Resolve physical constraints ---
        if desired_kw > 0:
            # Charging
            desired_kw = min(desired_kw, batt.max_charge_kw)
            max_charge_by_soc = (batt.max_soc_kwh - soc) / dt
            desired_kw = min(desired_kw, max_charge_by_soc)
            desired_kw = max(desired_kw, 0.0)

            batt_charge_kwh = desired_kw * dt        # Energy stored in battery
            charge_consumed_kwh = batt_charge_kwh / batt.one_way_efficiency
            batt_discharge_kwh = 0.0
            discharge_delivered_kwh = 0.0

        elif desired_kw < 0:
            # Discharging
            desired_kw = max(desired_kw, -batt.max_discharge_kw)
            max_discharge_by_soc = -(soc - batt.min_soc_kwh) / dt
            desired_kw = max(desired_kw, max_discharge_by_soc)
            desired_kw = min(desired_kw, 0.0)

            batt_discharge_kwh = abs(desired_kw) * dt   # Energy drawn from battery
            discharge_delivered_kwh = batt_discharge_kwh * batt.one_way_efficiency
            batt_charge_kwh = 0.0
            charge_consumed_kwh = 0.0

        else:
            batt_charge_kwh = 0.0
            charge_consumed_kwh = 0.0
            batt_discharge_kwh = 0.0
            discharge_delivered_kwh = 0.0

        # --- Energy balance ---
        # Bus equation: pv + grid_import + discharge_delivered
        #             = total_load + charge_consumed + grid_export
        net_demand = total_load + charge_consumed_kwh - pv - discharge_delivered_kwh

        if net_demand > 1e-9:
            grid_import_kwh = net_demand
            grid_export_kwh = 0.0
        elif net_demand < -1e-9:
            grid_import_kwh = 0.0
            grid_export_kwh = abs(net_demand)
        else:
            grid_import_kwh = 0.0
            grid_export_kwh = 0.0

        # Safety clamp (numerical rounding)
        grid_import_kwh = max(0.0, grid_import_kwh)
        grid_export_kwh = max(0.0, grid_export_kwh)

        # --- Export cap (DNSP limit) ---
        export_limit_kwh = config.export_limit_kw * dt
        pv_curtailed_kwh = max(0.0, grid_export_kwh - export_limit_kwh)
        grid_export_kwh = min(grid_export_kwh, export_limit_kwh)

        # --- Import cap (DNSP limit) ---
        import_limit_kwh = config.import_limit_kw * dt
        grid_import_kwh = min(grid_import_kwh, import_limit_kwh)

        # --- Costs ---
        import_cost = grid_import_kwh * import_price_effective
        export_revenue = grid_export_kwh * export_price_effective

        vpp_event = ts in event_ts_set
        vpp_revenue = 0.0
        if vpp_event and discharge_delivered_kwh > 0:
            vpp_revenue = discharge_delivered_kwh * vpp.event_payment_per_kwh

        throughput_kwh = batt_charge_kwh + batt_discharge_kwh
        degradation_cost = throughput_kwh * batt.degradation_cost_per_kwh

        # --- SOC update ---
        soc_start = soc
        soc = soc + batt_charge_kwh - batt_discharge_kwh
        soc = float(np.clip(soc, batt.min_soc_kwh, batt.max_soc_kwh))

        results.append({
            "timestamp":             ts,
            "soc_start_kwh":         round(soc_start, 6),
            "soc_end_kwh":           round(soc, 6),
            "pv_kwh":                round(pv, 6),
            "load_non_ev_kwh":       round(non_ev_load, 6),
            "ev_kwh":                round(ev, 6),
            "load_total_kwh":        round(total_load, 6),
            "batt_charge_kwh":       round(batt_charge_kwh, 6),
            "batt_discharge_kwh":    round(batt_discharge_kwh, 6),
            "charge_consumed_kwh":   round(charge_consumed_kwh, 6),
            "discharge_delivered_kwh": round(discharge_delivered_kwh, 6),
            "grid_import_kwh":       round(grid_import_kwh, 6),
            "grid_export_kwh":       round(grid_export_kwh, 6),
            "import_price":          round(import_price_effective, 6),
            "export_price":          round(export_price_effective, 6),
            "spot_price":            spot,
            "import_cost":           round(import_cost, 6),
            "export_revenue":        round(export_revenue, 6),
            "vpp_event":             vpp_event,
            "vpp_revenue":           round(vpp_revenue, 6),
            "degradation_cost":      round(degradation_cost, 6),
            "pv_curtailed_kwh":      round(pv_curtailed_kwh, 6),
        })

    return pd.DataFrame(results)


# ---------------------------------------------------------------------------
# Baseline (no battery) reference
# ---------------------------------------------------------------------------

def run_baseline(
    data: pd.DataFrame,
    config: SimulationConfig,
    ev_scheduler: EVScheduler,
) -> pd.DataFrame:
    """Compute the no-battery reference case for cost comparison.

    Returns a DataFrame with one row per interval showing the grid
    flows and costs without any battery dispatch.  This is used as
    the denominator in savings calculations.

    For the wholesale scenario, import and export are settled at the
    spot price so the baseline reflects what the household actually
    pays under that tariff structure (without any storage benefit).
    This ensures the bill-savings calculation is like-for-like: it
    measures the value added by the battery, not the tariff difference.
    """
    tariff = config.tariff
    df = data.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.sort_values("timestamp").reset_index(drop=True)

    pv_col = "pv_generation_kwh" if "pv_generation_kwh" in df.columns else None
    non_ev_col = (
        "load_non_ev_kwh" if "load_non_ev_kwh" in df.columns
        else "non_ev_kwh" if "non_ev_kwh" in df.columns
        else None
    )
    spot_col = "spot_price_kwh" if "spot_price_kwh" in df.columns else None

    if non_ev_col is None:
        raise ValueError("Dataset must contain load_non_ev_kwh or non_ev_kwh.")

    export_limit_kwh = config.export_limit_kw * config.dt_hours
    results = []

    for row in df.itertuples(index=False):
        ts = row.timestamp
        pv = float(getattr(row, pv_col, 0.0)) if pv_col else 0.0
        non_ev = float(getattr(row, non_ev_col))
        spot = float(getattr(row, spot_col)) if spot_col else float("nan")
        ev = ev_scheduler.get_ev_kwh(ts)
        total_load = non_ev + ev

        # Pricing: wholesale baseline settles at spot + margin; others use retail.
        if config.scenario == "wholesale" and not np.isnan(spot):
            import_price = spot + tariff.wholesale_margin_per_kwh
            export_price = spot
        elif config.scenario == "tou":
            import_price = tariff.tou_import_price(ts)
            export_price = tariff.feed_in_tariff
        else:
            import_price = tariff.flat_import_rate
            export_price = tariff.feed_in_tariff

        net = total_load - pv
        grid_import = max(0.0, net)
        grid_export = max(0.0, -net)

        # Apply the same caps as the battery simulation
        import_limit_kwh = config.import_limit_kw * config.dt_hours
        grid_import = min(grid_import, import_limit_kwh)
        grid_export = min(grid_export, export_limit_kwh)

        results.append({
            "timestamp":       ts,
            "pv_kwh":          round(pv, 6),
            "load_total_kwh":  round(total_load, 6),
            "grid_import_kwh": round(grid_import, 6),
            "grid_export_kwh": round(grid_export, 6),
            "import_price":    round(import_price, 6),
            "export_price":    round(export_price, 6),
            "import_cost":     round(grid_import * import_price, 6),
            "export_revenue":  round(grid_export * export_price, 6),
        })

    return pd.DataFrame(results)
