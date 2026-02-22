"""
evaluation.py
-------------
Computes per-scenario KPIs and cross-scenario comparison tables.

All monetary values are in AUD.  Energy in kWh.  Cycle counting uses
the energy-throughput method (half the total throughput divided by
battery capacity), which is standard and comparable across sizes.

Revenue separation
------------------
To avoid double-counting, each scenario's net benefit is split into
distinct, non-overlapping revenue streams:

  bill_savings        = baseline_net_cost - scenario_net_cost
                        (accounts for both import reduction and export change)
  arbitrage_profit    = sum(export_revenue) - sum(import_cost) adjusted
                        for the wholesale price differential  [wholesale only]
  vpp_revenue         = sum(event payments)  [vpp only]
  degradation_cost    = sum(throughput_kwh) * degradation_cost_per_kwh

  net_annual_benefit  = bill_savings + vpp_revenue - degradation_cost

Note: degradation_cost is subtracted in evaluation for ALL scenarios so
that comparisons are like-for-like.  The wholesale strategy accounts
for it in dispatch decisions; other strategies do not — this produces
conservative KPIs for the simpler strategies (correct behaviour, since
degradation is a real cost regardless of how the battery is used).
"""

from __future__ import annotations

from typing import Dict, Optional
import numpy as np
import pandas as pd

from .config import SimulationConfig


# ---------------------------------------------------------------------------
# Per-scenario KPI computation
# ---------------------------------------------------------------------------

def compute_kpis(
    sim_results: pd.DataFrame,
    baseline_results: pd.DataFrame,
    config: SimulationConfig,
    installed_cost_aud: Optional[float] = None,
) -> Dict[str, float]:
    """Compute all KPIs for one scenario simulation.

    Parameters
    ----------
    sim_results : pd.DataFrame
        Output of simulation.run_simulation().
    baseline_results : pd.DataFrame
        Output of simulation.run_baseline() for the same period and EV schedule.
    config : SimulationConfig
        Contains battery hardware and tariff configuration.
    installed_cost_aud : float, optional
        Total installed cost of the battery system in AUD.  Used for
        simple payback calculation.

    Returns
    -------
    dict
        KPI name → value.  Monetary values in AUD/year, energy in kWh/year.
    """
    batt = config.battery
    vpp = config.vpp
    dt = config.dt_hours

    s = sim_results   # shorthand
    b = baseline_results

    # ---- Energy flows ----
    total_pv_kwh           = s["pv_kwh"].sum()
    total_load_kwh         = s["load_total_kwh"].sum()
    total_import_kwh       = s["grid_import_kwh"].sum()
    total_export_kwh       = s["grid_export_kwh"].sum()
    total_charge_kwh       = s["batt_charge_kwh"].sum()
    total_discharge_kwh    = s["batt_discharge_kwh"].sum()
    total_throughput_kwh   = total_charge_kwh + total_discharge_kwh

    baseline_import_kwh    = b["grid_import_kwh"].sum()
    baseline_export_kwh    = b["grid_export_kwh"].sum()

    # ---- Financials ----
    scenario_import_cost   = s["import_cost"].sum()
    scenario_export_rev    = s["export_revenue"].sum()
    scenario_net_cost      = scenario_import_cost - scenario_export_rev

    baseline_import_cost   = b["import_cost"].sum()
    baseline_export_rev    = b["export_revenue"].sum()
    baseline_net_cost      = baseline_import_cost - baseline_export_rev

    bill_savings           = baseline_net_cost - scenario_net_cost
    vpp_revenue_total      = s["vpp_revenue"].sum()
    degradation_cost_total = total_throughput_kwh * batt.degradation_cost_per_kwh

    net_annual_benefit     = bill_savings + vpp_revenue_total - degradation_cost_total

    # ---- Cycles (energy-throughput method) ----
    # One full cycle = charging capacity_kwh then discharging capacity_kwh.
    # Count from the charge side only to avoid double-counting.
    cycles_per_year        = total_charge_kwh / batt.capacity_kwh if batt.capacity_kwh > 0 else 0.0

    # ---- Self-consumption ratio ----
    # Fraction of PV generation consumed on-site (not exported).
    pv_consumed            = total_pv_kwh - total_export_kwh
    self_consumption_pct   = (pv_consumed / total_pv_kwh * 100) if total_pv_kwh > 0 else 0.0

    # ---- Self-sufficiency ratio ----
    # Fraction of load met without importing from grid.
    self_sufficiency_pct   = ((total_load_kwh - total_import_kwh) / total_load_kwh * 100
                              if total_load_kwh > 0 else 0.0)

    # ---- Grid-charged fraction ----
    # What fraction of the energy drawn from the bus to charge the battery
    # came from the grid (rather than from co-incident PV surplus)?
    #
    # Per interval: PV surplus available for charging = (pv - non_ev_load).clip(0)
    #   grid portion = max(0, charge_consumed - pv_surplus)
    #
    # Denominator is total charge_consumed (bus-side energy) so the ratio
    # is bounded [0, 1] regardless of round-trip efficiency.
    s_aligned = s.copy()
    pv_surplus = (s_aligned["pv_kwh"] - s_aligned["load_non_ev_kwh"]).clip(lower=0.0)
    grid_charge_kwh = (s_aligned["charge_consumed_kwh"] - pv_surplus).clip(lower=0.0).sum()
    total_charge_consumed = s_aligned["charge_consumed_kwh"].sum()
    grid_charge_pct = (
        min(grid_charge_kwh / total_charge_consumed * 100, 100.0)
        if total_charge_consumed > 0 else 0.0
    )

    # ---- Export reduction ----
    export_reduction_kwh   = baseline_export_kwh - total_export_kwh
    export_reduction_pct   = (export_reduction_kwh / baseline_export_kwh * 100
                              if baseline_export_kwh > 0 else 0.0)

    # ---- VPP event stats ----
    vpp_events = s["vpp_event"].sum()
    vpp_energy_dispatched  = s.loc[s["vpp_event"], "discharge_delivered_kwh"].sum()

    # ---- Effective $/kWh stored ----
    # Net benefit per kWh cycled through the battery.
    effective_value_per_kwh = (net_annual_benefit / total_charge_kwh
                               if total_charge_kwh > 0 else 0.0)

    # ---- Payback ----
    simple_payback_years   = (installed_cost_aud / net_annual_benefit
                              if installed_cost_aud and net_annual_benefit > 0
                              else float("nan"))

    return {
        # Energy flows (kWh/year)
        "total_pv_kwh":             round(total_pv_kwh, 1),
        "total_load_kwh":           round(total_load_kwh, 1),
        "total_import_kwh":         round(total_import_kwh, 1),
        "total_export_kwh":         round(total_export_kwh, 1),
        "baseline_import_kwh":      round(baseline_import_kwh, 1),
        "baseline_export_kwh":      round(baseline_export_kwh, 1),
        "total_charge_kwh":         round(total_charge_kwh, 1),
        "total_discharge_kwh":      round(total_discharge_kwh, 1),
        "total_throughput_kwh":     round(total_throughput_kwh, 1),
        "grid_charge_kwh":          round(grid_charge_kwh, 1),

        # Financial (AUD/year)
        "baseline_net_cost":        round(baseline_net_cost, 2),
        "scenario_net_cost":        round(scenario_net_cost, 2),
        "bill_savings":             round(bill_savings, 2),
        "vpp_revenue":              round(vpp_revenue_total, 2),
        "degradation_cost":         round(degradation_cost_total, 2),
        "net_annual_benefit":       round(net_annual_benefit, 2),

        # Battery metrics
        "cycles_per_year":          round(cycles_per_year, 1),
        "self_consumption_pct":     round(self_consumption_pct, 1),
        "self_sufficiency_pct":     round(self_sufficiency_pct, 1),
        "grid_charge_pct":          round(grid_charge_pct, 1),
        "export_reduction_pct":     round(export_reduction_pct, 1),
        "effective_value_per_kwh":  round(effective_value_per_kwh, 4),

        # VPP metrics
        "vpp_event_count":          int(vpp_events),
        "vpp_energy_dispatched_kwh": round(vpp_energy_dispatched, 1),

        # Investment
        "simple_payback_years":     (round(simple_payback_years, 1)
                                     if not np.isnan(simple_payback_years) else None),
        "installed_cost_aud":       installed_cost_aud,
        "capacity_kwh":             batt.capacity_kwh,
        "scenario":                 config.scenario,
    }


# ---------------------------------------------------------------------------
# Cross-scenario comparison
# ---------------------------------------------------------------------------

def compare_scenarios(
    kpis_by_scenario: Dict[str, Dict],
    baseline_scenario: str = "passive",
) -> pd.DataFrame:
    """Build a comparison DataFrame across all scenarios.

    Parameters
    ----------
    kpis_by_scenario : dict
        {scenario_name: kpi_dict} as returned by compute_kpis().
    baseline_scenario : str
        The scenario to treat as the reference for incremental calculations.

    Returns
    -------
    pd.DataFrame
        Each row is one scenario; columns are KPIs.
        Includes an 'incremental_vs_passive' column showing benefit
        above the passive baseline.
    """
    rows = []
    for name, kpis in kpis_by_scenario.items():
        row = {"scenario": name}
        row.update(kpis)
        rows.append(row)

    df = pd.DataFrame(rows).set_index("scenario")

    # Add incremental benefit above passive
    if baseline_scenario in df.index:
        passive_benefit = df.loc[baseline_scenario, "net_annual_benefit"]
        df["incremental_vs_passive"] = (df["net_annual_benefit"] - passive_benefit).round(2)

    return df


def summary_table(
    kpis_by_scenario: Dict[str, Dict],
) -> pd.DataFrame:
    """Produce a compact human-readable summary table.

    Shows only the most decision-relevant KPIs for a quick comparison.
    """
    display_cols = [
        "net_annual_benefit",
        "bill_savings",
        "vpp_revenue",
        "degradation_cost",
        "cycles_per_year",
        "self_consumption_pct",
        "self_sufficiency_pct",
        "grid_charge_pct",
        "effective_value_per_kwh",
        "simple_payback_years",
    ]

    df = compare_scenarios(kpis_by_scenario)

    available = [c for c in display_cols if c in df.columns]
    return df[available].rename(columns={
        "net_annual_benefit":    "Net benefit ($/yr)",
        "bill_savings":          "Bill savings ($/yr)",
        "vpp_revenue":           "VPP revenue ($/yr)",
        "degradation_cost":      "Degradation cost ($/yr)",
        "cycles_per_year":       "Cycles/yr",
        "self_consumption_pct":  "Self-consumption %",
        "self_sufficiency_pct":  "Self-sufficiency %",
        "grid_charge_pct":       "Grid-charged %",
        "effective_value_per_kwh": "Effective $/kWh",
        "simple_payback_years":  "Payback (yrs)",
    })
