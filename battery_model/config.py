"""
config.py
---------
Dataclasses for battery hardware, tariff schedules, VPP parameters,
and top-level simulation configuration.

All monetary values are in AUD.  All energy values are in kWh.
All power values are in kW.  Time resolution is 5 minutes (dt = 1/12 h).
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Tuple


# Degradation cost ranges ($/kWh throughput) and defaults by battery chemistry.
# Used for dispatch-threshold validation in BatteryConfig.__post_init__ and
# for setting sensible defaults in run_scenarios.py.
CHEMISTRY_DEGRADATION_RANGES: dict[str, tuple[float, float]] = {
    "NMC": (0.08, 0.15),   # NMC: e.g. Tesla Powerwall, BYD HVM
    "LFP": (0.03, 0.06),   # LFP: e.g. Sungrow SBR, BYD LVL
}

CHEMISTRY_DEGRADATION_DEFAULTS: dict[str, float] = {
    "NMC": 0.12,
    "LFP": 0.05,
}

CHEMISTRY_RATED_CYCLES: dict[str, int] = {
    "NMC": 6000,
    "LFP": 10000,
}


# ---------------------------------------------------------------------------
# Battery hardware
# ---------------------------------------------------------------------------

@dataclass
class BatteryConfig:
    """Physical and economic parameters for a home battery system.

    Efficiency model: symmetric — each side of the round-trip applies
    sqrt(roundtrip_efficiency), so charging and discharging each carry
    half the round-trip loss.  This is accurate for AC-coupled systems.

    Degradation cost is applied per kWh of energy throughput (charge or
    discharge) and is used in dispatch decisions to prevent uneconomic
    cycling. It represents the marginal cost signal for capacity fade.

    Rated cycle life is the number of full cycles before replacement is
    needed. If annual cycles exceed this, a replacement cost equal to
    the installed cost is added to annual costs.

    Fixed O&M cost is applied as a percentage of capital cost per year,
    following NREL's approach for representing degradation-related costs.

    Chemistry guidance:
      NMC (e.g. Tesla Powerwall, BYD HVM):  $0.10–$0.15/kWh, 6000 cycles
      LFP (e.g. Sungrow SBR, BYD LVL):     $0.04–$0.06/kWh, 10000 cycles
    The default of $0.12/kWh is conservative for NMC; update to match
    the installed chemistry before reporting results.
    """
    capacity_kwh: float          # Usable nameplate capacity
    max_charge_kw: float         # Maximum AC charge power
    max_discharge_kw: float      # Maximum AC discharge power
    roundtrip_efficiency: float = 0.90   # End-to-end round-trip
    min_soc_fraction: float = 0.10       # Reserve (fraction of capacity)
    chemistry: str = "NMC"
    # Battery cell chemistry — controls validation of degradation_cost_per_kwh
    # and rated_cycles defaults.  Supported values: "NMC", "LFP".
    #   NMC: e.g. Tesla Powerwall, BYD HVM  — higher degradation, fewer cycles
    #   LFP: e.g. Sungrow SBR, BYD LVL     — lower degradation, more cycles
    # If the installed system is LFP, set chemistry="LFP" and update
    # degradation_cost_per_kwh and rated_cycles accordingly.
    degradation_cost_per_kwh: float = 0.12  # $/kWh throughput (for dispatch)
    rated_cycles: int = 6000    # Rated cycle life before replacement
    fixed_om_pct_capital: float = 0.025  # Fixed O&M as % of capital cost/year

    def __post_init__(self) -> None:
        """Validate that degradation_cost_per_kwh is consistent with chemistry."""
        supported = set(CHEMISTRY_DEGRADATION_RANGES)
        if self.chemistry not in supported:
            warnings.warn(
                f"BatteryConfig: unknown chemistry {self.chemistry!r}. "
                f"Supported values: {sorted(supported)}. "
                "Degradation cost will not be validated.",
                UserWarning,
                stacklevel=2,
            )
            return

        lo, hi = CHEMISTRY_DEGRADATION_RANGES[self.chemistry]
        if not (lo <= self.degradation_cost_per_kwh <= hi):
            warnings.warn(
                f"BatteryConfig: degradation_cost_per_kwh="
                f"{self.degradation_cost_per_kwh} $/kWh is outside the "
                f"expected range for {self.chemistry} chemistry "
                f"({lo}–{hi} $/kWh). "
                f"Recommended default for {self.chemistry}: "
                f"{CHEMISTRY_DEGRADATION_DEFAULTS[self.chemistry]} $/kWh. "
                "Update degradation_cost_per_kwh to match the installed "
                "chemistry before reporting results.",
                UserWarning,
                stacklevel=2,
            )

    @property
    def min_soc_kwh(self) -> float:
        return self.capacity_kwh * self.min_soc_fraction

    @property
    def max_soc_kwh(self) -> float:
        return self.capacity_kwh

    @property
    def one_way_efficiency(self) -> float:
        """Symmetric per-side efficiency: sqrt(η_rt)."""
        return self.roundtrip_efficiency ** 0.5

    def max_charge_kwh(self, dt_h: float) -> float:
        """Maximum energy that can enter the battery in one interval."""
        return self.max_charge_kw * dt_h

    def max_discharge_kwh(self, dt_h: float) -> float:
        """Maximum energy that can leave the battery in one interval."""
        return self.max_discharge_kw * dt_h

    @classmethod
    def gw_esa_3_10kw(cls) -> "BatteryConfig":
        """Configuration for GoodWe ESA-3-10kW battery system.
        
        Based on datasheet specifications.
        Assumes single unit; scale capacity and power for multiple units.
        """
        return cls(
            capacity_kwh=10.24,  # Nominal capacity
            max_charge_kw=10.0,
            max_discharge_kw=10.0,
            roundtrip_efficiency=0.95,
            min_soc_fraction=0.10,  # Conservative
            chemistry="NMC",
            degradation_cost_per_kwh=0.12,
            rated_cycles=6000,  # Conservative for NMC
            fixed_om_pct_capital=0.025,
        )


# ---------------------------------------------------------------------------
# Tariff schedule
# ---------------------------------------------------------------------------

@dataclass
class TariffConfig:
    """Retail electricity tariff structure.

    Flat rate is used by the passive and PV-buffer scenarios (these
    households are not on a time-of-use plan).

    ToU rates are used by the ToU-optimisation scenario.

    Feed-in tariff is applied to all exported energy regardless of
    scenario (it is a network-level settlement, not a retail decision).

    Peak window is defined as [peak_start_hour, peak_end_hour) in 24-hour
    local time.  Weekends are off-peak by default.

    Default values are representative of a Victorian residential flat-rate
    plan with a voluntary ToU structure.  Update to match the actual
    retailer tariff before use.
    """
    # ---- flat / baseline tariff (Scenarios A and B) ----
    flat_import_rate: float = 0.30   # $/kWh

    # ---- ToU import rates (Scenario C) ----
    peak_rate: float = 0.48          # $/kWh  (3 pm–9 pm weekdays)
    offpeak_rate: float = 0.22       # $/kWh  (all other times)

    # ---- Export (all scenarios) ----
    feed_in_tariff: float = 0.05     # $/kWh  (single export rate)

    # ---- Wholesale plan variable margin (Amber-style plans only) ----
    wholesale_margin_per_kwh: float = 0.006
    # $/kWh added to the spot price on imports for the wholesale scenario.
    # Represents network/metering charges passed through by the retailer on
    # top of the raw wholesale spot price (e.g. Amber Electric network tariff
    # component).  Applied to import only; exports settle at bare spot price.
    # Typical range: $0.004–$0.010/kWh depending on DNSP and plan.
    # Does NOT include the fixed subscription fee (modelled separately in
    # SimulationConfig.wholesale_subscription_aud_per_year).

    # ---- Peak window definition ----
    peak_start_hour: int = 15        # inclusive (3 pm)
    peak_end_hour: int = 21          # exclusive (9 pm)
    peak_weekdays_only: bool = True  # True → Sat/Sun are off-peak

    def import_price(self, ts) -> float:
        """Return the applicable import rate for a given timestamp (flat)."""
        return self.flat_import_rate

    def tou_import_price(self, ts) -> float:
        """Return the ToU import rate for a given timestamp."""
        if self.peak_weekdays_only and ts.dayofweek >= 5:
            return self.offpeak_rate
        if self.peak_start_hour <= ts.hour < self.peak_end_hour:
            return self.peak_rate
        return self.offpeak_rate

    def is_peak(self, ts) -> bool:
        """True if the timestamp falls within the ToU peak window."""
        if self.peak_weekdays_only and ts.dayofweek >= 5:
            return False
        return self.peak_start_hour <= ts.hour < self.peak_end_hour


# ---------------------------------------------------------------------------
# VPP / aggregator event configuration
# ---------------------------------------------------------------------------

@dataclass
class VPPConfig:
    """Parameters governing the synthetic VPP event schedule.

    Events are generated deterministically from the canonical-year
    dataset using a fixed random seed, so results are fully reproducible.

    Events occur only during peak tariff windows (when grid stress is
    highest).  During an event the battery is commanded to discharge
    at full power regardless of the base strategy; the homeowner
    receives event_payment_per_kwh for every kWh dispatched.

    Availability_buffer_hours is the margin added before and after each
    event during which the base strategy is suspended to ensure the
    battery is sufficiently charged before the event begins.
    """
    event_payment_per_kwh: float = 0.50   # $/kWh dispatched in events
    events_per_year: int = 30
    event_duration_minutes: int = 60
    availability_buffer_minutes: int = 60  # Pre-event charging window
    random_seed: int = 42


# ---------------------------------------------------------------------------
# Top-level simulation configuration
# ---------------------------------------------------------------------------

@dataclass
class SimulationConfig:
    """Bundles all sub-configs and names the scenario."""
    scenario: str            # e.g. "passive", "pv_buffer", "tou", "wholesale", "vpp"
    battery: BatteryConfig
    tariff: TariffConfig = field(default_factory=TariffConfig)
    vpp: VPPConfig = field(default_factory=VPPConfig)
    dt_minutes: int = 5      # Interval length in minutes

    # --- Grid connection limits ---
    export_limit_kw: float = 5.0
    # Maximum power that can be exported to the grid at any instant (kW).
    # Enforced as a hard per-interval cap on grid_export_kwh.
    # 5 kW is the standard Victorian residential limit; update to match
    # the actual DNSP export constraint for the connection being modelled.
    # Set to float('inf') to disable (not recommended for reporting).

    import_limit_kw: float = 10.0
    # Maximum power that can be imported from the grid at any instant (kW).
    # Enforced as a hard per-interval cap on grid_import_kwh.
    # 10 kW is a common residential limit; update to match the actual
    # DNSP import constraint for the connection being modelled.
    # Set to float('inf') to disable.

    # --- Wholesale plan fixed costs ---
    wholesale_subscription_aud_per_year: float = 396.0
    # Annual fixed fee for a wholesale-exposure plan such as Amber Electric.
    # Deducted from net_annual_benefit in evaluation for the wholesale scenario
    # only, so that payback comparisons against standard retail tariffs are
    # like-for-like.  Update to the current plan rate before reporting.

    @property
    def dt_hours(self) -> float:
        return self.dt_minutes / 60.0

    # Convenience factory methods for common battery sizes ----------------

    @classmethod
    def make(
        cls,
        scenario: str,
        capacity_kwh: float,
        installed_cost_aud: float | None = None,
        **kwargs,
    ) -> "SimulationConfig":
        """Create a SimulationConfig with sensible hardware defaults.

        Charge/discharge power is set to C/2 (2-hour rate), which is
        conservative and representative of residential AC-coupled units.
        Installed cost is stored as metadata only (not used in physics).
        """
        batt = BatteryConfig(
            capacity_kwh=capacity_kwh,
            max_charge_kw=capacity_kwh / 2.0,
            max_discharge_kw=capacity_kwh / 2.0,
            **kwargs,
        )
        cfg = cls(scenario=scenario, battery=batt)
        if installed_cost_aud is not None:
            cfg._installed_cost_aud = installed_cost_aud
        return cfg
