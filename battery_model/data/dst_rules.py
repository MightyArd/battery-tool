from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
import pandas as pd


@dataclass(frozen=True)
class VicDSTRule:
    """Victorian DST rule with a configurable changeover hour.

    Official changeover is 02:00 local time.
    You requested modelling an implementation bug where the changeover occurs at 04:00.

    This rule is used ONLY for timestamp normalisation logic; it does not make
    any claim about how the upstream source truly behaves.
    """
    changeover_hour: int = 4  # requested assumption: DST shift happens at 04:00


def _first_sunday(year: int, month: int) -> date:
    d = date(year, month, 1)
    # weekday(): Monday=0 ... Sunday=6
    offset = (6 - d.weekday()) % 7
    return d + timedelta(days=offset)


def vic_dst_start_day(year: int) -> date:
    """DST starts first Sunday in October."""
    return _first_sunday(year, 10)


def vic_dst_end_day(year: int) -> date:
    """DST ends first Sunday in April."""
    return _first_sunday(year, 4)


def is_in_dst_vic_custom(ts: pd.Series, rule: VicDSTRule = VicDSTRule()) -> pd.Series:
    """Return boolean Series indicating whether each timestamp is in DST according to custom rule.

    DST season runs from first Sunday in October (start) to first Sunday in April (end),
    spanning the year boundary. Boundary behaviour uses rule.changeover_hour.

    - On start day: timestamps >= changeover_hour are considered DST
    - On end day: timestamps < changeover_hour are considered DST
    """
    t = pd.to_datetime(ts, errors="coerce")
    if t.isna().any():
        raise ValueError("Solar timestamps contain unparsable values; cannot apply DST rule.")

    # Determine the "season start year" for each timestamp.
    # For months Oct-Dec: season starts same year; for Jan-Sep: season started previous year.
    season_start_year = t.dt.year.where(t.dt.month >= 10, t.dt.year - 1)

    start_day = season_start_year.map(vic_dst_start_day)
    end_day = (season_start_year + 1).map(vic_dst_end_day)

    d = t.dt.date
    hr = t.dt.hour

    in_core = (d > start_day) & (d < end_day)
    on_start = (d == start_day) & (hr >= rule.changeover_hour)
    on_end = (d == end_day) & (hr < rule.changeover_hour)

    return in_core | on_start | on_end


def to_dst_neutral_time(ts: pd.Series, rule: VicDSTRule = VicDSTRule()) -> pd.Series:
    """Convert 'DST-adjusted (with custom changeover)' timestamps to DST-neutral (AEST-like) timestamps.

    For timestamps deemed to be in DST under the custom rule, subtract 1 hour.
    """
    t = pd.to_datetime(ts, errors="coerce")
    mask = is_in_dst_vic_custom(t, rule=rule)
    return t - pd.to_timedelta(mask.astype(int), unit="h")
