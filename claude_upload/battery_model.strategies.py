"""
strategies.py
-------------
Five concrete battery control paradigms.

Each strategy implements a single method:

    decide(context) -> float

which returns the desired net battery power in kW:
    > 0  =  charge  (battery absorbs energy)
    < 0  =  discharge  (battery delivers energy)
    = 0  =  idle

The simulation engine is responsible for enforcing physical constraints
(SOC limits, power limits, efficiency).  Strategies return unconstrained
desired power; they never need to respect physics themselves.

Context dict passed to decide():
    soc_kwh        : current SOC in kWh (at start of interval)
    pv_kwh         : PV generation this interval (kWh)
    load_kwh       : total household load this interval (kWh, including EV)
    timestamp      : pd.Timestamp (AEST, interval end)
    import_price   : $/kWh import tariff this interval
    export_price   : $/kWh feed-in tariff this interval
    spot_price     : $/kWh wholesale spot price this interval (may be NaN)
    battery        : BatteryConfig instance
    tariff         : TariffConfig instance

Strategies are pure functions of context — no simulation state is stored
in the strategy itself, with the exception of the wholesale day-plan
which is precomputed once per calendar day.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Dict, Any, Optional, List
import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Abstract base
# ---------------------------------------------------------------------------

class Strategy(ABC):
    """Abstract battery dispatch strategy."""
    name: str = "base"

    @abstractmethod
    def decide(self, context: Dict[str, Any]) -> float:
        """Return desired battery power in kW (+ = charge, - = discharge)."""


# ---------------------------------------------------------------------------
# A. Passive / rule-based
# ---------------------------------------------------------------------------

class PassiveController(Strategy):
    """Deterministic heuristic control — no optimisation, no price response.

    Rules (in priority order):
    1. If PV surplus exists (pv > load), charge from that surplus.
    2. If load exceeds PV (pv < load) and SOC > min, discharge to reduce import.
    3. Never grid-charge.
    4. Never export from battery (only export direct PV surplus).

    This represents how most home batteries behave out of the box with
    factory firmware.  It is the correct behavioural baseline — not a
    simplified version of a smarter strategy.
    """
    name = "passive"

    def decide(self, context: Dict[str, Any]) -> float:
        pv = context["pv_kwh"]
        load = context["load_kwh"]
        soc = context["soc_kwh"]
        batt = context["battery"]
        dt = context.get("dt_hours", 1 / 12)

        net = pv - load  # positive = PV surplus, negative = deficit

        if net > 0:
            # PV surplus: charge battery up to max charge rate
            desired_kw = net / dt
            return min(desired_kw, batt.max_charge_kw)
        else:
            # Demand exceeds PV: discharge to cover deficit (but not below min SOC)
            deficit_kw = abs(net) / dt
            headroom_kw = max(0.0, soc - batt.min_soc_kwh) / dt
            return -min(deficit_kw, headroom_kw, batt.max_discharge_kw)


# ---------------------------------------------------------------------------
# B. PV buffer / self-consumption maximiser
# ---------------------------------------------------------------------------

class SelfConsumptionController(Strategy):
    """Maximise solar self-consumption with zero grid charging.

    Objective: minimise grid import and grid export simultaneously
    by using the battery as a buffer for PV surplus.

    Rules:
    - Charge whenever PV exceeds load (up to available surplus and battery limits).
    - Discharge whenever load exceeds PV (up to available SOC and battery limits).
    - NEVER charge from the grid regardless of price.
    - Export only occurs when PV > load AND battery is at max SOC.

    This is the classic "solar self-consumption buffer" configuration
    as shipped by Enphase, SolarEdge, and most AC-coupled inverters.
    It must NOT be conflated with ToU optimisation.
    """
    name = "pv_buffer"

    def decide(self, context: Dict[str, Any]) -> float:
        pv = context["pv_kwh"]
        load = context["load_kwh"]
        soc = context["soc_kwh"]
        batt = context["battery"]
        dt = context.get("dt_hours", 1 / 12)

        net = pv - load

        if net > 0:
            # PV surplus: absorb into battery (no price consideration)
            return min(net / dt, batt.max_charge_kw)
        else:
            # Deficit: discharge to meet load (preserving min SOC reserve)
            available_kw = max(0.0, soc - batt.min_soc_kwh) / dt
            return -min(abs(net) / dt, available_kw, batt.max_discharge_kw)


# ---------------------------------------------------------------------------
# C. ToU tariff optimiser
# ---------------------------------------------------------------------------

class TariffOptimiser(Strategy):
    """Minimise electricity cost against a known ToU tariff schedule.

    Allowed behaviour (unlike PV Buffer):
    - Grid-charge during off-peak windows when the spread justifies it.
    - Discharge during peak windows.

    Constraint (unlike Wholesale):
    - Uses retail tariff schedule only, not stochastic spot prices.
    - No intra-day price forecasting beyond the known schedule.

    Grid charging logic:
    - Only charge from grid if the off-peak rate is lower than the peak
      rate minus twice the degradation cost (to cover round-trip loss
      and avoid false arbitrage).
    - Only charge if the battery is below max SOC and the time is
      outside the peak window (to preserve discharge headroom).

    PV surplus is still absorbed preferentially regardless of tariff.
    """
    name = "tou"

    def decide(self, context: Dict[str, Any]) -> float:
        pv = context["pv_kwh"]
        load = context["load_kwh"]
        soc = context["soc_kwh"]
        batt = context["battery"]
        tariff = context["tariff"]
        ts = context["timestamp"]
        import_price = context["import_price"]
        dt = context.get("dt_hours", 1 / 12)

        net = pv - load

        # --- Absorb PV surplus first (always) ---
        if net > 0:
            return min(net / dt, batt.max_charge_kw)

        # --- Peak: discharge to displace expensive import ---
        if tariff.is_peak(ts):
            available_kw = max(0.0, soc - batt.min_soc_kwh) / dt
            # Discharge at full rate; we want to export our stored offpeak charge
            deficit_kw = abs(net) / dt
            return -min(deficit_kw, available_kw, batt.max_discharge_kw)

        # --- Off-peak: optionally grid-charge if spread is worthwhile ---
        spread = tariff.peak_rate - tariff.offpeak_rate
        min_spread = 2.0 * batt.degradation_cost_per_kwh / batt.one_way_efficiency
        headroom_kw = (batt.max_soc_kwh - soc) / dt

        if spread >= min_spread and headroom_kw > 0:
            # Charge at full rate to maximise headroom for peak discharge
            return min(headroom_kw, batt.max_charge_kw)

        # --- Otherwise idle ---
        return 0.0


# ---------------------------------------------------------------------------
# D. Wholesale / Amber-style MPC arbitrage
# ---------------------------------------------------------------------------

class MPCArbitrageEngine(Strategy):
    """Maximise arbitrage value against 5-minute stochastic spot prices.

    Approach:
    - Once per calendar day (at the first interval of each day), builds a
      day plan by identifying the cheapest intervals for charging and the
      most expensive intervals for discharging.
    - The plan is based on the day's price series from the dataset (which
      acts as a 24-hour ahead forecast — realistic for Amber customers
      who receive day-ahead price projections).
    - Dispatch is only executed if the expected spread exceeds the minimum
      required to cover round-trip losses plus degradation cost.

    Degradation:
    - Each kWh cycled costs degradation_cost_per_kwh (from BatteryConfig).
    - This is factored into the minimum viable spread calculation.

    Avoiding perfect foresight:
    - The day plan uses the price series as a schedule-consistent forecast.
      For a typical-year simulation this is a reasonable approximation since
      the typical year IS the expected future.
    - For historical backtesting, the caller should pass only lagged prices
      to avoid look-ahead bias (see simulation.py for how this is handled).
    """
    name = "wholesale"

    def __init__(self, price_series: pd.Series):
        """
        Parameters
        ----------
        price_series : pd.Series
            Index = pd.Timestamp (5-min), values = spot_price_kwh.
            The full simulation period's price series.  Day plans are
            sliced from this at runtime.
        """
        self._prices = price_series
        self._current_date: Optional[pd.Timestamp] = None
        self._charge_set: set = set()    # Timestamps: charge this interval
        self._discharge_set: set = set() # Timestamps: discharge this interval

    def _build_day_plan(self, date, batt) -> None:
        """Precompute charge/discharge timestamps for a calendar day."""
        day_prices = self._prices[
            (self._prices.index.date == date)
        ]
        if day_prices.empty:
            self._charge_set = set()
            self._discharge_set = set()
            return

        # Minimum spread to justify a cycle (accounting for both charge and
        # discharge legs and degradation on each)
        eta = batt.one_way_efficiency
        min_spread = (batt.degradation_cost_per_kwh / eta) + \
                     (batt.degradation_cost_per_kwh * eta)

        # Capacity determines how many intervals are needed to fill/empty
        usable_kwh = batt.max_soc_kwh - batt.min_soc_kwh
        dt = 1 / 12  # hours per interval
        intervals_to_fill = int(np.ceil(usable_kwh / (batt.max_charge_kw * dt)))
        intervals_to_empty = int(np.ceil(usable_kwh / (batt.max_discharge_kw * dt)))

        sorted_asc = day_prices.sort_values()
        sorted_desc = day_prices.sort_values(ascending=False)

        charge_candidates = sorted_asc.head(intervals_to_fill)
        discharge_candidates = sorted_desc.head(intervals_to_empty)

        # Only execute if spread between plans is economically viable
        avg_charge_price = charge_candidates.mean()
        avg_discharge_price = discharge_candidates.mean()
        expected_spread = avg_discharge_price - avg_charge_price

        if expected_spread >= min_spread:
            self._charge_set = set(charge_candidates.index)
            self._discharge_set = set(discharge_candidates.index)
        else:
            # Spread insufficient — sit idle all day
            self._charge_set = set()
            self._discharge_set = set()

    def decide(self, context: Dict[str, Any]) -> float:
        ts = context["timestamp"]
        soc = context["soc_kwh"]
        pv = context["pv_kwh"]
        load = context["load_kwh"]
        batt = context["battery"]
        dt = context.get("dt_hours", 1 / 12)

        # Rebuild day plan at day boundary
        today = ts.date()
        if today != self._current_date:
            self._current_date = today
            self._build_day_plan(today, batt)

        net = pv - load

        # PV surplus always absorbed first (free energy)
        if net > 0:
            surplus_kw = net / dt
            # Plus any additional grid charging if in a charge window
            if ts in self._charge_set:
                headroom_kw = (batt.max_soc_kwh - soc) / dt
                return min(surplus_kw + batt.max_charge_kw, headroom_kw, batt.max_charge_kw)
            return min(surplus_kw, batt.max_charge_kw)

        # Planned discharge window
        if ts in self._discharge_set:
            available_kw = max(0.0, soc - batt.min_soc_kwh) / dt
            return -min(available_kw, batt.max_discharge_kw)

        # Planned charge window (grid charge)
        if ts in self._charge_set:
            headroom_kw = max(0.0, batt.max_soc_kwh - soc) / dt
            return min(headroom_kw, batt.max_charge_kw)

        # Default: cover load deficit from battery (opportunistic)
        deficit_kw = abs(net) / dt
        available_kw = max(0.0, soc - batt.min_soc_kwh) / dt
        if available_kw > 0:
            return -min(deficit_kw, available_kw, batt.max_discharge_kw)

        return 0.0


# ---------------------------------------------------------------------------
# E. VPP / external dispatch wrapper
# ---------------------------------------------------------------------------

class ExternalDispatchWrapper(Strategy):
    """Wraps another strategy and overrides during VPP event windows.

    During a VPP event:
    - Battery is dispatched at full discharge power regardless of the
      base strategy's decision.
    - Revenue is recorded as event_payment_per_kwh per kWh dispatched
      (handled in simulation.py, not here).

    During pre-event availability buffer:
    - Battery is commanded to charge at full rate to ensure headroom for
      the upcoming event.

    Outside events and buffers:
    - The base strategy controls dispatch normally.

    This correctly models reduced homeowner autonomy — the VPP operator
    can override at any time within contracted windows.
    """
    name = "vpp"

    def __init__(
        self,
        base_strategy: Strategy,
        event_timestamps: set,
        buffer_timestamps: Optional[set] = None,
    ):
        """
        Parameters
        ----------
        base_strategy : Strategy
            The homeowner's preferred strategy when not in an event.
        event_timestamps : set of pd.Timestamp
            Intervals during which the VPP overrides to full discharge.
        buffer_timestamps : set of pd.Timestamp, optional
            Pre-event intervals during which the battery pre-charges.
        """
        self._base = base_strategy
        self._events = event_timestamps
        self._buffers = buffer_timestamps or set()

    def decide(self, context: Dict[str, Any]) -> float:
        ts = context["timestamp"]
        soc = context["soc_kwh"]
        batt = context["battery"]
        dt = context.get("dt_hours", 1 / 12)

        if ts in self._events:
            # VPP dispatch: full discharge
            available_kw = max(0.0, soc - batt.min_soc_kwh) / dt
            return -min(available_kw, batt.max_discharge_kw)

        if ts in self._buffers:
            # Pre-event: charge to ensure headroom
            headroom_kw = max(0.0, batt.max_soc_kwh - soc) / dt
            return min(headroom_kw, batt.max_charge_kw)

        # Normal operation
        return self._base.decide(context)


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------

STRATEGY_MAP = {
    "passive":   PassiveController,
    "pv_buffer": SelfConsumptionController,
    "tou":       TariffOptimiser,
    "wholesale": MPCArbitrageEngine,
    "vpp":       ExternalDispatchWrapper,
}


def build_strategy(
    scenario: str,
    price_series: Optional[pd.Series] = None,
    base_strategy: Optional[Strategy] = None,
    event_timestamps: Optional[set] = None,
    buffer_timestamps: Optional[set] = None,
) -> Strategy:
    """Return the correct Strategy instance for the given scenario name."""
    s = scenario.lower().replace("-", "_")

    if s == "passive":
        return PassiveController()

    elif s == "pv_buffer":
        return SelfConsumptionController()

    elif s == "tou":
        return TariffOptimiser()

    elif s == "wholesale":
        if price_series is None:
            raise ValueError("price_series required for wholesale strategy")
        return MPCArbitrageEngine(price_series)

    elif s == "vpp":
        if base_strategy is None:
            base_strategy = TariffOptimiser()
        if event_timestamps is None:
            raise ValueError("event_timestamps required for vpp strategy")
        return ExternalDispatchWrapper(base_strategy, event_timestamps, buffer_timestamps)

    else:
        raise ValueError(
            f"Unknown scenario {scenario!r}. "
            f"Choose from: passive, pv_buffer, tou, wholesale, vpp."
        )
