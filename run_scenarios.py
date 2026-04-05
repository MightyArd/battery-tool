"""
run_scenarios.py
----------------
Top-level entry point for the battery model.

Runs all five scenarios for one or more battery sizes against the
typical-year dataset (or the interval truth for historical backtesting)
and writes:
  - results/simulation_detail_{scenario}_{size}kWh.parquet  (interval-level)
  - results/kpis_summary.csv                                 (all KPIs)
  - results/scenario_comparison.csv                          (cross-scenario table)

Usage
-----
  python run_scenarios.py [--data typical|truth] [--sizes 5 10 13.5]
                          [--installed-cost 6000 10000 13500]

Example
-------
  python run_scenarios.py --data typical --sizes 10 --installed-cost 10000
"""

from __future__ import annotations

import argparse
import warnings
from pathlib import Path
from typing import List, Optional

import pandas as pd

from battery_model.config import (
    BatteryConfig, SimulationConfig, TariffConfig, VPPConfig,
    CHEMISTRY_DEGRADATION_DEFAULTS,
)
from battery_model.io import (
    load_interval_truth, load_typical_year, load_prices,
    INTERVAL_TRUTH_PATH, TYPICAL_YEAR_PATH, PRICES_5MIN_PATH,
)
from battery_model.strategies import build_strategy
from battery_model.ev_scheduler import build_ev_scheduler
from battery_model.simulation import (
    run_simulation, run_baseline, generate_vpp_events,
)
from battery_model.evaluation import compute_kpis, summary_table

RESULTS_DIR = Path("results")

# ---------------------------------------------------------------------------
# Scenario registry — defines what changes per scenario
# ---------------------------------------------------------------------------

SCENARIOS = [
    "passive",
    "pv_buffer",
    "tou",
    "wholesale",
    "vpp",
    "zerohero",
]


def run_all_scenarios(
    data: pd.DataFrame,
    battery_sizes: List[float],
    installed_costs: Optional[List[float]],
    tariff: TariffConfig,
    vpp_config: VPPConfig,
    prices: Optional[pd.Series],
    output_dir: Path,
    write_detail: bool = True,
    export_limit_kw: float = 5.0,
    import_limit_kw: float = 10.0,
    wholesale_subscription_aud: float = 396.0,
    chemistry: str = "NMC",
    degradation_cost_per_kwh: Optional[float] = None,
) -> pd.DataFrame:
    """Run all scenarios × all battery sizes and return the KPI summary."""

    output_dir.mkdir(parents=True, exist_ok=True)
    timestamps = pd.DatetimeIndex(pd.to_datetime(data["timestamp"]))

    # Pre-generate VPP event schedule (shared across all VPP runs for consistency)
    event_ts, buffer_ts = generate_vpp_events(timestamps, tariff, vpp_config)

    all_kpis = []

    for i, cap_kwh in enumerate(battery_sizes):
        installed_cost = (installed_costs[i]
                          if installed_costs and i < len(installed_costs)
                          else None)

        print(f"\n{'='*60}")
        print(f"Battery: {cap_kwh} kWh  (cost: ${installed_cost or 'unknown'})")
        print(f"{'='*60}")

        # Resolve degradation cost: explicit override → chemistry default.
        deg_cost = (
            degradation_cost_per_kwh
            if degradation_cost_per_kwh is not None
            else CHEMISTRY_DEGRADATION_DEFAULTS.get(chemistry, 0.12)
        )
        batt = BatteryConfig(
            capacity_kwh=cap_kwh,
            max_charge_kw=cap_kwh / 2.0,
            max_discharge_kw=cap_kwh / 2.0,
            chemistry=chemistry,
            degradation_cost_per_kwh=deg_cost,
        )

        for scenario in SCENARIOS:
            print(f"  Running scenario: {scenario} ...", end=" ", flush=True)

            cfg = SimulationConfig(
                scenario=scenario,
                battery=batt,
                tariff=tariff,
                vpp=vpp_config,
                export_limit_kw=export_limit_kw,
                import_limit_kw=import_limit_kw,
                wholesale_subscription_aud_per_year=wholesale_subscription_aud,
            )

            # --- EV scheduler ---
            ev_sched = build_ev_scheduler(
                scenario=scenario,
                data=data,
                tariff=tariff,
                event_timestamps=event_ts,
                buffer_timestamps=buffer_ts,
            )

            # --- Strategy ---
            price_series = prices if scenario == "wholesale" else None
            if scenario == "vpp":
                from battery_model.strategies import TariffOptimiser, ExternalDispatchWrapper
                base_strat = TariffOptimiser()
                strategy = ExternalDispatchWrapper(base_strat, event_ts, buffer_ts)
            else:
                strategy = build_strategy(
                    scenario=scenario,
                    price_series=price_series,
                )

            # --- Run simulation ---
            sim = run_simulation(
                data=data,
                config=cfg,
                strategy=strategy,
                ev_scheduler=ev_sched,
                event_timestamps=event_ts if scenario == "vpp" else None,
            )

            # --- Baseline (same EV schedule as this scenario) ---
            baseline = run_baseline(data=data, config=cfg, ev_scheduler=ev_sched)

            # --- KPIs ---
            kpis = compute_kpis(
                sim_results=sim,
                baseline_results=baseline,
                config=cfg,
                installed_cost_aud=installed_cost,
            )
            all_kpis.append(kpis)

            # --- Optional interval-level output ---
            if write_detail:
                fname = output_dir / f"detail_{scenario}_{cap_kwh}kWh.parquet"
                sim.to_parquet(fname, index=False)

            print(f"done  (net benefit: ${kpis['net_annual_benefit']:.2f}/yr)")

    kpi_df = pd.DataFrame(all_kpis)

    # --- Wholesale vs flat-tariff counterfactual ---
    # For each battery size, compute the incremental benefit of using a
    # wholesale plan instead of a standard flat-tariff plan (pv_buffer).
    # This separates "tariff value" from "storage value" in the wholesale
    # scenario, and is the Δ referred to in criterion #11 of the audit.
    if "pv_buffer" in kpi_df["scenario"].values and "wholesale" in kpi_df["scenario"].values:
        pv_buffer_benefits = (
            kpi_df[kpi_df["scenario"] == "pv_buffer"]
            .set_index("capacity_kwh")["net_annual_benefit"]
        )
        def _wholesale_delta(row):
            if row["scenario"] == "wholesale" and row["capacity_kwh"] in pv_buffer_benefits.index:
                return round(row["net_annual_benefit"] - pv_buffer_benefits[row["capacity_kwh"]], 2)
            return None
        kpi_df["wholesale_vs_flat_delta"] = kpi_df.apply(_wholesale_delta, axis=1)

    kpi_df.to_csv(output_dir / "kpis_summary.csv", index=False)

    summary = summary_table({
        row["scenario"]: row for _, row in kpi_df.iterrows()
    })
    summary.to_csv(output_dir / "scenario_comparison.csv")

    return kpi_df


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args():
    ap = argparse.ArgumentParser(
        description="Run all five battery scenarios for specified battery sizes."
    )
    ap.add_argument(
        "--data", choices=["typical", "truth"], default="typical",
        help="Dataset to use: 'typical' (default) or 'truth' (2024 actuals).",
    )
    ap.add_argument(
        "--sizes", nargs="+", type=float,
        default=[5.0, 10.0, 13.5, 15.0],
        help="Battery capacities in kWh.",
    )
    ap.add_argument(
        "--installed-cost", nargs="+", type=float,
        default=None,
        help="Installed cost in AUD, one per size (optional).",
    )
    ap.add_argument(
        "--no-detail", action="store_true",
        help="Skip writing per-interval Parquet detail files.",
    )
    ap.add_argument(
        "--flat-rate", type=float, default=0.30,
        help="Flat import tariff in $/kWh (default: 0.30).",
    )
    ap.add_argument(
        "--peak-rate", type=float, default=0.48,
        help="ToU peak import tariff in $/kWh (default: 0.48).",
    )
    ap.add_argument(
        "--offpeak-rate", type=float, default=0.22,
        help="ToU off-peak import tariff in $/kWh (default: 0.22).",
    )
    ap.add_argument(
        "--fit", type=float, default=0.05,
        help="Feed-in tariff in $/kWh (default: 0.05).",
    )
    ap.add_argument(
        "--export-limit", type=float, default=5.0,
        help=(
            "DNSP export cap in kW (default: 5.0). "
            "This is the maximum power that can be exported to the grid at "
            "any instant. Set to a very large number to disable (not recommended)."
        ),
    )
    ap.add_argument(
        "--import-limit", type=float, default=10.0,
        help=(
            "DNSP import cap in kW (default: 10.0). "
            "This is the maximum power that can be imported from the grid at "
            "any instant. Set to a very large number to disable."
        ),
    )
    ap.add_argument(
        "--subscription-cost", type=float, default=396.0,
        help=(
            "Annual wholesale plan subscription fee in AUD (default: 396.0). "
            "Deducted from the wholesale scenario net benefit. "
            "Update to the current Amber Electric plan rate before reporting."
        ),
    )
    ap.add_argument(
        "--chemistry", choices=["NMC", "LFP"], default="NMC",
        help=(
            "Battery cell chemistry (default: NMC). "
            "Controls the default degradation_cost_per_kwh used in dispatch "
            "decisions and validates that the specified value is in range. "
            "NMC (e.g. Tesla Powerwall, BYD HVM): default $0.12/kWh, 6000 cycles. "
            "LFP (e.g. Sungrow SBR, BYD LVL): default $0.05/kWh, 10000 cycles."
        ),
    )
    ap.add_argument(
        "--degradation-cost", type=float, default=None,
        help=(
            "Degradation cost in $/kWh throughput (optional). "
            "Overrides the chemistry-based default. "
            "Used only as a dispatch threshold to prevent uneconomic cycling; "
            "financial degradation is modelled separately as fixed O&M."
        ),
    )
    ap.add_argument(
        "--wholesale-margin", type=float, default=0.006,
        help=(
            "Per-kWh network/metering margin added to spot price on imports "
            "for the wholesale scenario (default: 0.006 $/kWh). "
            "Represents charges passed through by plans like Amber Electric "
            "on top of the raw wholesale RRP. Applied to imports only; "
            "exports settle at bare spot. Typical range: $0.004–$0.010/kWh."
        ),
    )
    return ap.parse_args()


def main():
    args = parse_args()

    # ---- Load data ----
    if args.data == "typical":
        print(f"Loading typical year from {TYPICAL_YEAR_PATH} ...")
        data = load_typical_year(TYPICAL_YEAR_PATH)
    else:
        print(f"Loading interval truth from {INTERVAL_TRUTH_PATH} ...")
        data = load_interval_truth(INTERVAL_TRUTH_PATH)

    # ---- Load spot prices for wholesale scenario ----
    prices = None
    if PRICES_5MIN_PATH.exists():
        print(f"Loading spot prices from {PRICES_5MIN_PATH} ...")
        prices = load_prices(PRICES_5MIN_PATH)
        # Align price index to data timestamps
        data_ts = pd.to_datetime(data["timestamp"])
        prices = prices.reindex(data_ts, method="ffill")
        data = data.copy()
        data["spot_price_kwh"] = prices.values
    else:
        warnings.warn(
            f"Spot price file not found: {PRICES_5MIN_PATH}. "
            "Wholesale scenario will use spot_price_kwh from the dataset if present, "
            "otherwise it will fall back to flat tariff pricing.",
            UserWarning,
        )
        if "spot_price_kwh" in data.columns:
            prices = data.set_index("timestamp")["spot_price_kwh"]

    # ---- Tariff config ----
    tariff = TariffConfig(
        flat_import_rate=args.flat_rate,
        peak_rate=args.peak_rate,
        offpeak_rate=args.offpeak_rate,
        feed_in_tariff=args.fit,
        wholesale_margin_per_kwh=args.wholesale_margin,
    )

    vpp_config = VPPConfig()

    print(f"\nRunning {len(SCENARIOS)} scenarios × {len(args.sizes)} battery sizes "
          f"= {len(SCENARIOS) * len(args.sizes)} simulations\n")

    kpis = run_all_scenarios(
        data=data,
        battery_sizes=args.sizes,
        installed_costs=args.installed_cost,
        tariff=tariff,
        vpp_config=vpp_config,
        prices=prices,
        output_dir=RESULTS_DIR,
        write_detail=not args.no_detail,
        export_limit_kw=args.export_limit,
        import_limit_kw=args.import_limit,
        wholesale_subscription_aud=args.subscription_cost,
        chemistry=args.chemistry,
        degradation_cost_per_kwh=args.degradation_cost,
    )

    print(f"\n\nResults written to {RESULTS_DIR}/")
    print("\nKey results (net benefit per year, first battery size):\n")
    size_filter = kpis["capacity_kwh"] == args.sizes[0]
    print(kpis.loc[size_filter, ["scenario", "capacity_kwh", "net_annual_benefit",
                                  "cycles_per_year", "self_consumption_pct",
                                  "simple_payback_years"]].to_string(index=False))


if __name__ == "__main__":
    main()
