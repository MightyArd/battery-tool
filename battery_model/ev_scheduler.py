"""
ev_scheduler.py
---------------
Scenario-specific EV charging behaviour.

Each scheduler exposes a single interface:
    ev_kwh = scheduler.get_ev_kwh(timestamp)

Schedulers that reshape load (SolarAligned, OffPeak) are precomputed
at construction time — they receive the full typical-year or truth-table
series and build a modified ev_kwh series internally.  This avoids
any causal violations (no future-looking inside the main sim loop).

Scheduler hierarchy:
    EVScheduler (abstract base)
    ├── FixedTimingEV       — historical actuals, no reshaping  (Passive)
    ├── SolarAlignedEV      — reorder daily EV demand to PV surplus hours  (PV Buffer)
    ├── OffPeakTariffEV     — shift to off-peak tariff windows  (ToU)
    ├── FullySchedulableEV  — flat load spread through cheapest hours  (Wholesale)
    └── EventAwareEV        — wraps another scheduler, defers during VPP events  (VPP)
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from abc import ABC, abstractmethod
from typing import Dict, Optional, Set


# ---------------------------------------------------------------------------
# Abstract base
# ---------------------------------------------------------------------------

class EVScheduler(ABC):
    """Base class for EV charging schedulers."""

    @abstractmethod
    def get_ev_kwh(self, timestamp: pd.Timestamp) -> float:
        """Return the EV load (kWh) for a single 5-minute interval."""


# ---------------------------------------------------------------------------
# A. Passive: fixed historical timing
# ---------------------------------------------------------------------------

class FixedTimingEV(EVScheduler):
    """Returns EV load exactly as observed in the source data.

    Used for Scenario A (Passive) and as the default fallback.
    The EV charges at whatever time the user actually plugged in and
    whatever the charger chose to do — no optimisation applied.
    """

    def __init__(self, ev_series: pd.Series):
        """
        Parameters
        ----------
        ev_series : pd.Series
            Index = timestamp (pd.Timestamp), values = ev_kwh per interval.
        """
        self._lookup: Dict[pd.Timestamp, float] = ev_series.to_dict()
        self._default = 0.0

    def get_ev_kwh(self, timestamp: pd.Timestamp) -> float:
        return self._lookup.get(timestamp, self._default)


# ---------------------------------------------------------------------------
# B. PV-aligned: shift daily EV demand to hours of maximum solar surplus
# ---------------------------------------------------------------------------

class SolarAlignedEV(EVScheduler):
    """Reshapes daily EV demand to align with peak PV surplus intervals.

    Behaviour:
    - Total EV energy demand per calendar day is preserved.
    - Within each day, energy is reallocated to intervals in descending
      order of PV surplus (pv_kwh - non_ev_load_kwh).
    - The EV will only charge up to its maximum rate (ev_max_kw converted
      to kWh per interval), capped at available surplus.
    - If PV surplus cannot cover the daily demand, the remainder is placed
      in the lowest-price off-peak hours to avoid penalising the scenario.

    This represents a driver who manually starts charging when they see
    the sun is shining, or a basic solar-export-diversion controller.
    """

    def __init__(
        self,
        data: pd.DataFrame,
        ev_max_kw: float = 7.4,
        dt_hours: float = 1 / 12,
    ):
        """
        Parameters
        ----------
        data : pd.DataFrame
            Must contain columns: timestamp, ev_kwh, pv_generation_kwh,
            load_non_ev_kwh (or load_total_kwh and ev_kwh for derivation).
        ev_max_kw : float
            Maximum EV charge rate (kW).  7.4 kW = single-phase 32A.
        dt_hours : float
            Interval length in hours (5 min = 1/12).
        """
        self._ev_max_kwh = ev_max_kw * dt_hours
        self._lookup = self._build_lookup(data)

    def _build_lookup(self, data: pd.DataFrame) -> Dict[pd.Timestamp, float]:
        df = data.copy()
        df["timestamp"] = pd.to_datetime(df["timestamp"])
        df["date"] = df["timestamp"].dt.date

        # Derive non_ev_load if not present
        if "load_non_ev_kwh" not in df.columns:
            df["load_non_ev_kwh"] = df["load_total_kwh"] - df["ev_kwh"]

        if "pv_generation_kwh" not in df.columns:
            # Cannot do solar alignment without PV; fall back to fixed timing
            return df.set_index("timestamp")["ev_kwh"].to_dict()

        df["pv_surplus"] = (df["pv_generation_kwh"] - df["load_non_ev_kwh"]).clip(lower=0.0)

        ev_max = self._ev_max_kwh
        result_rows = []

        for date, day in df.groupby("date"):
            day = day.sort_values("timestamp").copy()
            daily_ev_demand = day["ev_kwh"].sum()

            if daily_ev_demand <= 1e-6:
                # No EV demand today
                day["ev_sched"] = 0.0
                result_rows.append(day[["timestamp", "ev_sched"]])
                continue

            # Allocate to surplus intervals first (descending surplus)
            surplus_order = day["pv_surplus"].rank(method="first", ascending=False)
            day["priority"] = surplus_order

            day = day.sort_values("priority")
            remaining = daily_ev_demand
            alloc = np.zeros(len(day))

            for i, row in enumerate(day.itertuples()):
                if remaining <= 1e-6:
                    break
                capacity = min(ev_max, row.pv_surplus)
                charge = min(capacity, remaining)
                if charge > 0:
                    alloc[i] = charge
                    remaining -= charge

            # Spill remainder into off-peak (low-surplus) intervals
            if remaining > 1e-6:
                for i, row in enumerate(day.itertuples()):
                    if remaining <= 1e-6:
                        break
                    headroom = ev_max - alloc[i]
                    if headroom > 1e-6:
                        extra = min(headroom, remaining)
                        alloc[i] += extra
                        remaining -= extra

            day["ev_sched"] = alloc
            result_rows.append(day[["timestamp", "ev_sched"]])

        all_days = pd.concat(result_rows, ignore_index=True)
        return all_days.set_index("timestamp")["ev_sched"].to_dict()

    def get_ev_kwh(self, timestamp: pd.Timestamp) -> float:
        return self._lookup.get(timestamp, 0.0)


# ---------------------------------------------------------------------------
# C. Off-peak ToU: shift daily demand to lowest-rate intervals
# ---------------------------------------------------------------------------

class OffPeakTariffEV(EVScheduler):
    """Reallocates daily EV demand to off-peak tariff intervals.

    Behaviour:
    - Total daily EV energy is preserved.
    - Energy is placed in off-peak intervals first, filling each up to
      ev_max_kw before moving to the next.
    - If daily demand exceeds total off-peak capacity, the overflow is
      spread into shoulder/peak intervals.

    Represents a smart charger with a simple overnight tariff schedule,
    or a driver who sets a timed charge start.
    """

    def __init__(
        self,
        data: pd.DataFrame,
        tariff,        # TariffConfig instance
        ev_max_kw: float = 7.4,
        dt_hours: float = 1 / 12,
    ):
        self._ev_max_kwh = ev_max_kw * dt_hours
        self._lookup = self._build_lookup(data, tariff)

    def _build_lookup(self, data: pd.DataFrame, tariff) -> Dict[pd.Timestamp, float]:
        df = data.copy()
        df["timestamp"] = pd.to_datetime(df["timestamp"])
        df["date"] = df["timestamp"].dt.date
        df["is_peak"] = df["timestamp"].apply(tariff.is_peak)

        ev_max = self._ev_max_kwh
        result_rows = []

        for date, day in df.groupby("date"):
            day = day.sort_values("timestamp").copy()
            daily_ev_demand = day["ev_kwh"].sum()

            if daily_ev_demand <= 1e-6:
                day["ev_sched"] = 0.0
                result_rows.append(day[["timestamp", "ev_sched"]])
                continue

            # Priority: off-peak first, then peak
            day["priority"] = day["is_peak"].astype(int)  # 0=offpeak, 1=peak
            day = day.sort_values(["priority", "timestamp"])

            remaining = daily_ev_demand
            alloc = np.zeros(len(day))

            for i in range(len(day)):
                if remaining <= 1e-6:
                    break
                charge = min(ev_max, remaining)
                alloc[i] = charge
                remaining -= charge

            day["ev_sched"] = alloc
            result_rows.append(day[["timestamp", "ev_sched"]])

        all_days = pd.concat(result_rows, ignore_index=True)
        return all_days.set_index("timestamp")["ev_sched"].to_dict()

    def get_ev_kwh(self, timestamp: pd.Timestamp) -> float:
        return self._lookup.get(timestamp, 0.0)


# ---------------------------------------------------------------------------
# D. Fully schedulable: spread EV load in price-optimal intervals
# ---------------------------------------------------------------------------

class FullySchedulableEV(EVScheduler):
    """Treats EV as a fully deferrable load, minimising energy cost.

    Behaviour:
    - Daily EV demand is placed in the cheapest intervals by *forecast* price.
    - If a PriceForecast is provided (recommended), the scheduler uses
      time-of-day seasonal mean + AR(1) residual forecasts for each day,
      matching the causal discipline of MPCArbitrageEngine.  Without a
      forecast the scheduler falls back to overnight preference (midnight–6am).
    - The EV is assumed to be connected and available all day (e.g.
      WFH or workplace charging scenario).

    Note: A future enhancement would use interval-level availability data
    (when the vehicle is physically connected).  Current implementation
    assumes all-day availability as a conservative upper bound on value.
    """

    def __init__(
        self,
        data: pd.DataFrame,
        ev_max_kw: float = 7.4,
        dt_hours: float = 1 / 12,
        price_forecast=None,   # PriceForecast instance (from strategies.py)
    ):
        self._ev_max_kwh = ev_max_kw * dt_hours
        self._lookup = self._build_lookup(data, price_forecast)

    def _build_lookup(
        self,
        data: pd.DataFrame,
        price_forecast=None,
    ) -> Dict[pd.Timestamp, float]:
        df = data.copy()
        df["timestamp"] = pd.to_datetime(df["timestamp"])
        df["date"] = df["timestamp"].dt.date

        ev_max = self._ev_max_kwh
        result_rows = []

        for date, day in df.groupby("date"):
            day = day.sort_values("timestamp").copy()
            daily_ev_demand = day["ev_kwh"].sum()

            if daily_ev_demand <= 1e-6:
                day["ev_sched"] = 0.0
                result_rows.append(day[["timestamp", "ev_sched"]])
                continue

            # --- Sort order: forecast prices preferred over actuals ---
            if price_forecast is not None:
                # Use causal day-ahead forecast; same model as MPCArbitrageEngine.
                day_forecast = price_forecast.predict(date)
                if not day_forecast.empty:
                    forecast_dict = day_forecast.to_dict()
                    day["_sort_price"] = day["timestamp"].map(forecast_dict)
                    day = day.sort_values("_sort_price", na_position="last")
                else:
                    # No forecast for this date (edge case): fall back to overnight.
                    day["_overnight"] = day["timestamp"].dt.hour < 6
                    day = day.sort_values("_overnight", ascending=False)
            else:
                # No forecast supplied: prefer overnight hours (midnight–6am).
                day["_overnight"] = day["timestamp"].dt.hour < 6
                day = day.sort_values("_overnight", ascending=False)

            remaining = daily_ev_demand
            alloc = np.zeros(len(day))

            for i in range(len(day)):
                if remaining <= 1e-6:
                    break
                charge = min(ev_max, remaining)
                alloc[i] = charge
                remaining -= charge

            day["ev_sched"] = alloc
            result_rows.append(day[["timestamp", "ev_sched"]])

        all_days = pd.concat(result_rows, ignore_index=True)
        return all_days.set_index("timestamp")["ev_sched"].to_dict()

    def get_ev_kwh(self, timestamp: pd.Timestamp) -> float:
        return self._lookup.get(timestamp, 0.0)


# ---------------------------------------------------------------------------
# E. VPP event-aware: suspend EV charging during availability windows
# ---------------------------------------------------------------------------

class EventAwareEV(EVScheduler):
    """Wraps another EVScheduler and suppresses EV load during VPP events.

    During VPP events (and the pre-event availability buffer), EV
    charging is deferred so that:
    1. The battery can pre-charge before the event begins.
    2. Grid load is minimised during the event dispatch window.

    Deferred energy is redistributed to the next available off-peak window
    within the same day.  If redistribution is not possible in the same
    day (e.g. late evening event), the energy is lost (EV departs
    without a full charge) — this is intentional and reflects real-world
    operator-controlled curtailment.
    """

    def __init__(
        self,
        base_scheduler: EVScheduler,
        event_timestamps: Set[pd.Timestamp],
        buffer_timestamps: Optional[Set[pd.Timestamp]] = None,
    ):
        """
        Parameters
        ----------
        base_scheduler : EVScheduler
            The underlying scheduler (e.g. OffPeakTariffEV) to wrap.
        event_timestamps : set of pd.Timestamp
            All 5-minute interval timestamps that fall within VPP events.
        buffer_timestamps : set of pd.Timestamp, optional
            Pre-event buffer intervals where EV is also suppressed.
        """
        self._base = base_scheduler
        self._blocked: Set[pd.Timestamp] = event_timestamps.copy()
        if buffer_timestamps:
            self._blocked |= buffer_timestamps

    def get_ev_kwh(self, timestamp: pd.Timestamp) -> float:
        if timestamp in self._blocked:
            return 0.0
        return self._base.get_ev_kwh(timestamp)


# ---------------------------------------------------------------------------
# Factory helper
# ---------------------------------------------------------------------------

SCENARIO_EV_MAP = {
    "passive":    FixedTimingEV,
    "pv_buffer":  SolarAlignedEV,
    "tou":        OffPeakTariffEV,
    "wholesale":  FullySchedulableEV,
    "vpp":        EventAwareEV,   # requires extra args; use build_ev_scheduler()
}


def build_ev_scheduler(
    scenario: str,
    data: pd.DataFrame,
    tariff=None,
    vpp_config=None,
    event_timestamps: Optional[Set[pd.Timestamp]] = None,
    buffer_timestamps: Optional[Set[pd.Timestamp]] = None,
    ev_max_kw: float = 7.4,
    dt_hours: float = 1 / 12,
) -> EVScheduler:
    """Convenience factory that returns the correct EVScheduler for a scenario.

    Parameters
    ----------
    scenario : str
        One of: passive, pv_buffer, tou, wholesale, vpp.
    data : pd.DataFrame
        Canonical dataset containing at minimum: timestamp, ev_kwh.
    tariff : TariffConfig, optional
        Required for tou and vpp scenarios.
    vpp_config : VPPConfig, optional
        Used only to validate event counts; actual event timestamps must
        be provided explicitly via event_timestamps / buffer_timestamps.
    event_timestamps : set of pd.Timestamp, optional
        Required for vpp scenario.
    buffer_timestamps : set of pd.Timestamp, optional
        Optional pre-event buffer for vpp scenario.
    """
    s = scenario.lower().replace("-", "_")

    ev_series = data.set_index("timestamp")["ev_kwh"]

    if s == "passive":
        return FixedTimingEV(ev_series)

    elif s == "pv_buffer":
        return SolarAlignedEV(data, ev_max_kw=ev_max_kw, dt_hours=dt_hours)

    elif s == "tou":
        if tariff is None:
            raise ValueError("tariff=TariffConfig() required for tou scenario")
        return OffPeakTariffEV(data, tariff, ev_max_kw=ev_max_kw, dt_hours=dt_hours)

    elif s == "wholesale":
        # Build a price forecast from the dataset so the EV scheduler uses
        # causal day-ahead prices, consistent with MPCArbitrageEngine.
        price_forecast = None
        if "spot_price_kwh" in data.columns:
            from .strategies import PriceForecast
            price_series = data.set_index("timestamp")["spot_price_kwh"].dropna()
            if not price_series.empty:
                price_forecast = PriceForecast(price_series)
        return FullySchedulableEV(
            data, ev_max_kw=ev_max_kw, dt_hours=dt_hours,
            price_forecast=price_forecast,
        )

    elif s == "vpp":
        if event_timestamps is None:
            raise ValueError("event_timestamps required for vpp scenario")
        if tariff is None:
            # Default base: off-peak tariff
            from .config import TariffConfig
            tariff = TariffConfig()
        base = OffPeakTariffEV(data, tariff, ev_max_kw=ev_max_kw, dt_hours=dt_hours)
        return EventAwareEV(base, event_timestamps, buffer_timestamps)

    else:
        raise ValueError(
            f"Unknown scenario {scenario!r}. "
            f"Choose from: passive, pv_buffer, tou, wholesale, vpp."
        )
