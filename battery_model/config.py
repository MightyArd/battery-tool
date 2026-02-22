"""
config.py
---------
Dataclasses for battery hardware, tariff schedules, VPP parameters,
and top-level simulation configuration.

All monetary values are in AUD.  All energy values are in kWh.
All power values are in kW.  Time resolution is 5 minutes (dt = 1/12 h).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Tuple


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
    discharge) and is subtracted from trading revenue in the wholesale
    scenario.  It represents the amortised cost of capacity fade.
    A typical value is $0.10–$0.15/kWh for a lithium-ion system.
    """
    capacity_kwh: float          # Usable nameplate capacity
    max_charge_kw: float         # Maximum AC charge power
    max_discharge_kw: float      # Maximum AC discharge power
    roundtrip_efficiency: float = 0.90   # End-to-end round-trip
    min_soc_fraction: float = 0.10       # Reserve (fraction of capacity)
    degradation_cost_per_kwh: float = 0.12  # $/kWh throughput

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
