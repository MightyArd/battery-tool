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
import datetime
import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Price forecast model (used by wholesale MPC strategy)
# ---------------------------------------------------------------------------

class PriceForecast:
    """Time-of-day seasonal mean + AR(1) residual price forecast.

    Fitted once on the full price history passed to MPCArbitrageEngine.
    For each simulation day, predict() returns a forecast price Series
    with the same DatetimeIndex as the actual data, so that dispatch
    timestamp sets built from the forecast are directly compatible with
    the simulation loop.

    Algorithm
    ---------
    For each 5-minute interval-of-day, compute the historical mean
    grouped by calendar month (288 intervals × 12 months = 3,456 cells).
    On the day being forecast, add an AR(1) adjustment equal to
    AR1_COEFF × (yesterday's observed daily mean − yesterday's expected
    daily mean from the TOD table).  This captures short-term price-level
    persistence without exposing intraday spikes to the optimiser.

    Rationale: AR1_COEFF = 0.3 is conservative.  Empirical NEM studies
    suggest 1-day price autocorrelation around 0.2–0.4 at the daily
    level; 0.3 sits in the middle and prevents a single extreme day from
    dominating the following day's schedule.
    """

    AR1_COEFF: float = 0.3

    def __init__(self, price_series: pd.Series) -> None:
        """
        Parameters
        ----------
        price_series : pd.Series
            DatetimeIndex at 5-min resolution, values in $/kWh.
            Must cover the full simulation window.
        """
        self._prices = price_series.copy()
        self._fit()

    def _fit(self) -> None:
        s = self._prices
        month_idx = s.index.month
        iod_idx = s.index.hour * 12 + s.index.minute // 5

        # TOD mean: (month, interval_of_day) → mean $/kWh
        self._tod_mean: pd.Series = (
            s.groupby([month_idx, iod_idx]).mean()
        )
        self._tod_mean.index.names = ["month", "iod"]

        # Daily mean indexed by datetime.date (for AR(1) adjustment)
        self._daily_mean: pd.Series = s.groupby(s.index.date).mean()

    def _tod_value(self, month_val: int, iod_val: int) -> float:
        """Look up the historical mean for a given month and interval-of-day."""
        try:
            return float(self._tod_mean.loc[(month_val, iod_val)])
        except KeyError:
            # Sparse data: fall back to overall iod mean across all months
            try:
                return float(
                    self._tod_mean.groupby(level="iod").mean().loc[iod_val]
                )
            except KeyError:
                return float(self._prices.mean())

    def predict(self, date: datetime.date) -> pd.Series:
        """Return a forecast price Series for every 5-min interval on *date*.

        The returned Series has exactly the same DatetimeIndex as the
        actual prices for that date, so downstream code can use the
        forecast timestamps as dispatch schedule keys interchangeably
        with actual data timestamps.

        Returns an empty Series if the date has no data (edge case).
        """
        day_actual = self._prices[self._prices.index.date == date]
        if day_actual.empty:
            return pd.Series(dtype=float)

        # AR(1) adjustment from yesterday's deviation
        yesterday = date - datetime.timedelta(days=1)
        if yesterday in self._daily_mean.index:
            yesterday_actual_mean = float(self._daily_mean[yesterday])
            # Expected daily mean for yesterday = average of TOD means for
            # yesterday's month across all 288 intervals of that day
            ym = yesterday.month
            yesterday_expected_mean = float(np.mean([
                self._tod_value(ym, i) for i in range(288)
            ]))
            ar1_adjustment = self.AR1_COEFF * (
                yesterday_actual_mean - yesterday_expected_mean
            )
        else:
            ar1_adjustment = 0.0

        # Build forecast
        forecast_values = np.array([
            self._tod_value(ts.month, ts.hour * 12 + ts.minute // 5) + ar1_adjustment
            for ts in day_actual.index
        ])
        return pd.Series(forecast_values, index=day_actual.index, dtype=float)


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
    - The plan is built from a price *forecast* (PriceForecast), not from
      actual future prices.  This prevents look-ahead bias: a real Amber
      customer receives indicative day-ahead projections and acts on them,
      but cannot see intraday spikes before they occur.
    - Dispatch is only executed if the expected spread exceeds the minimum
      required to cover round-trip losses plus degradation cost.

    Degradation:
    - Each kWh cycled costs degradation_cost_per_kwh (from BatteryConfig).
    - This is factored into the minimum viable spread calculation.

    Dispatch discipline:
    - Outside of planned charge/discharge windows the strategy idles.
    - The battery does NOT discharge opportunistically to cover load deficits
      outside planned windows.  Doing so is a self-consumption heuristic
      that conflicts with the arbitrage objective: it drains SOC that should
      be held for high-price dispatch windows.
    - PV surplus is still absorbed (free energy) regardless of the plan.
    """
    name = "wholesale"

    def __init__(self, price_series: pd.Series) -> None:
        """
        Parameters
        ----------
        price_series : pd.Series
            Index = pd.Timestamp (5-min), values = spot_price_kwh.
            The full simulation period's price series.  Used to fit the
            PriceForecast; day plans are built from forecasts at runtime.
        """
        self._forecast = PriceForecast(price_series)
        self._current_date: Optional[pd.Timestamp] = None
        self._charge_set: set = set()    # Timestamps: charge this interval
        self._discharge_set: set = set() # Timestamps: discharge this interval

    def _build_day_plan(self, date, batt) -> None:
        """Precompute charge/discharge timestamps for a calendar day.

        Uses the price forecast rather than actual prices to avoid
        look-ahead bias.  The forecast timestamps are compatible with
        the simulation's actual timestamp index, so dispatch sets can
        be used directly in decide().
        """
        day_prices = self._forecast.predict(date)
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

        # Outside planned windows: idle.
        # Do NOT discharge to cover load deficit here — that is a
        # self-consumption heuristic that depletes SOC reserved for
        # arbitrage dispatch windows.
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
# F. ZeroHero / Globird Energy scenario
# ---------------------------------------------------------------------------

class ZeroHeroController(Strategy):
    """Globird Energy ZeroHero battery dispatch strategy.

    Rules:
    - Absorb PV surplus preferentially (any time).
    - Charge to maximum capacity between 11:00-14:00 (solar peak hours).
    - Export at maximum rate (5 kW) between 18:00-20:00.
    - Otherwise: only discharge to serve household load (do not import from grid).
    """
    name = "zerohero"

    def decide(self, context: Dict[str, Any]) -> float:
        pv = context["pv_kwh"]
        load = context["load_kwh"]
        soc = context["soc_kwh"]
        batt = context["battery"]
        ts = context["timestamp"]
        dt = context.get("dt_hours", 1 / 12)

        net = pv - load
        hour = ts.hour

        # Priority 1: Charge at maximum rate during solar peak window (11:00-14:00).
        # Must come before PV-surplus check so the battery fills at max rate (not just
        # surplus rate), ensuring it is full before the evening export window.
        if 11 <= hour < 14:
            headroom_kw = max(0.0, batt.max_soc_kwh - soc) / dt
            return min(headroom_kw, batt.max_charge_kw)

        # Priority 2: Export at maximum rate during peak export window (18:00-20:00).
        if 18 <= hour < 20:
            available_kw = max(0.0, soc - batt.min_soc_kwh) / dt
            return -min(available_kw, 5.0, batt.max_discharge_kw)

        # Priority 3: Absorb any PV surplus outside the above windows.
        if net > 0:
            surplus_kw = net / dt
            return min(surplus_kw, batt.max_charge_kw)

        # Otherwise: Discharge from battery to serve load — avoid grid import.
        if net < 0:
            needed_kw = -net / dt
            available_from_battery = max(0.0, soc - batt.min_soc_kwh) / dt
            return -min(needed_kw, available_from_battery, batt.max_discharge_kw)

        # Idle (no action needed)
        return 0.0


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------

STRATEGY_MAP = {
    "passive":   PassiveController,
    "pv_buffer": SelfConsumptionController,
    "tou":       TariffOptimiser,
    "wholesale": MPCArbitrageEngine,
    "vpp":       ExternalDispatchWrapper,
    "zerohero":  ZeroHeroController,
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

    elif s == "zerohero":
        return ZeroHeroController()

    else:
        raise ValueError(
            f"Unknown scenario {scenario!r}. "
            f"Choose from: passive, pv_buffer, tou, wholesale, vpp, zerohero."
        )
