from __future__ import annotations

import os
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Iterable, Optional, Tuple, List

import pandas as pd


# -----------------------------
# Config
# -----------------------------
DEFAULT_SOLAR_CSV = os.environ.get("SOLAR_CSV", r"data\Solar_data.csv")

# First "generation" occurs when power exceeds this threshold (kW).
# Increase to 0.2–0.3 if your inverter reports noisy non-zero overnight.
SOLAR_POWER_THRESHOLD_KW = float(os.environ.get("SOLAR_POWER_THRESHOLD_KW", "0.10"))

# Days before/after DST event to average over
WINDOW_DAYS = int(os.environ.get("DST_WINDOW_DAYS", "7"))

# Interpretation thresholds
SAME_MINUTES_TOL = int(os.environ.get("DST_SAME_MINUTES_TOL", "10"))     # ~same if <= 10 min
DST_SHIFT_TARGET = int(os.environ.get("DST_SHIFT_TARGET", "60"))         # expected DST shift
DST_SHIFT_TOL = int(os.environ.get("DST_SHIFT_TOL", "20"))               # ~DST shift if within 60±20


@dataclass(frozen=True)
class DSTChangeDay:
    day: date
    kind: str  # "start" or "end"


def _require_file(path: str) -> None:
    assert os.path.exists(path), f"Missing file: {path}"


def _first_sunday(year: int, month: int) -> date:
    d = date(year, month, 1)
    offset = (6 - d.weekday()) % 7  # Sunday=6
    return d + timedelta(days=offset)


def vic_dst_change_days(years: Iterable[int]) -> List[DSTChangeDay]:
    """Victoria: DST starts first Sunday in October; ends first Sunday in April."""
    out: List[DSTChangeDay] = []
    for y in years:
        out.append(DSTChangeDay(day=_first_sunday(y, 10), kind="start"))
        out.append(DSTChangeDay(day=_first_sunday(y, 4), kind="end"))
    out.sort(key=lambda x: x.day)
    return out


def _load_solar(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    assert len(df) > 0, "Solar CSV is empty."

    # Expected columns for your dataset
    assert "Time" in df.columns, "Expected solar column 'Time' not found."
    power_col = "Total active power(kW)"
    assert power_col in df.columns, f"Expected solar column '{power_col}' not found."

    df = df.copy()
    df["ts"] = pd.to_datetime(df["Time"], errors="coerce")
    df = df[df["ts"].notna()].copy()
    assert len(df) > 0, "No valid timestamps parsed from Solar CSV."

    df["power_kw"] = pd.to_numeric(df[power_col], errors="coerce").fillna(0.0)
    return df[["ts", "power_kw"]]


def _first_generation_minutes_for_day(df: pd.DataFrame, d: date, threshold_kw: float) -> Optional[int]:
    """Minutes since midnight of first timestamp where power > threshold on date d."""
    day_df = df[df["ts"].dt.date == d]
    if day_df.empty:
        return None
    mask = day_df["power_kw"] > threshold_kw
    if not mask.any():
        return None
    first_ts: pd.Timestamp = day_df.loc[mask, "ts"].min()
    return int(first_ts.hour * 60 + first_ts.minute)


def _avg_first_generation_minutes(
    df: pd.DataFrame,
    center_day: date,
    days: int,
    threshold_kw: float,
) -> Tuple[Optional[float], Optional[float], int, int]:
    """Average first-generation time over days before vs after center_day."""
    before: List[int] = []
    after: List[int] = []

    for i in range(1, days + 1):
        d_before = center_day - timedelta(days=i)
        d_after = center_day + timedelta(days=i)

        mb = _first_generation_minutes_for_day(df, d_before, threshold_kw)
        ma = _first_generation_minutes_for_day(df, d_after, threshold_kw)

        if mb is not None:
            before.append(mb)
        if ma is not None:
            after.append(ma)

    avg_before = float(sum(before) / len(before)) if before else None
    avg_after = float(sum(after) / len(after)) if after else None
    return avg_before, avg_after, len(before), len(after)


def _fmt_minutes(m: Optional[float]) -> str:
    if m is None:
        return "N/A"
    hh = int(m) // 60
    mm = int(round(m - hh * 60))
    return f"{hh:02d}:{mm:02d}"


def _classify_shift(delta_minutes: Optional[float]) -> str:
    if delta_minutes is None:
        return "insufficient data"

    ad = abs(delta_minutes)
    if ad <= SAME_MINUTES_TOL:
        return "no DST shift (fixed-clock likely)"
    if abs(ad - DST_SHIFT_TARGET) <= DST_SHIFT_TOL:
        return "≈1h shift (DST-adjusting likely)"
    return "shift present, not ≈1h (investigate)"


def test_solar_dst_first_generation_shift():
    """
    Solar-only DST diagnostic:
    - Enumerate VIC DST start/end dates across solar dataset years.
    - For each event, compute average first-generation time in WINDOW_DAYS before vs after.
    - If shift ~0 => solar likely not adjusting for DST.
    - If shift ~±60 => solar likely adjusting for DST.
    """

    _require_file(DEFAULT_SOLAR_CSV)
    sol = _load_solar(DEFAULT_SOLAR_CSV)

    years = sorted(sol["ts"].dt.year.unique().tolist())
    assert years, "No years found in solar timestamps."

    dst_events = vic_dst_change_days(years)

    print("\n[Solar DST Diagnostic]")
    print(f"  File: {DEFAULT_SOLAR_CSV}")
    print(f"  Threshold (kW): {SOLAR_POWER_THRESHOLD_KW}")
    print(f"  Window (days): {WINDOW_DAYS}")
    print(f"  Years in data: {years[0]}–{years[-1]}")

    print("\n  event_day    kind    avg_before  nB   avg_after  nA   delta(min)   interpretation")
    print("  ----------  ------  ----------  ---  ---------  ---  ----------   ------------------------------")

    observed = 0
    likely_dst_adjusting = 0
    likely_fixed_clock = 0

    for ev in dst_events:
        # Only evaluate events where we have at least some nearby data;
        # we do not require the DST day itself to exist.
        avg_b, avg_a, n_b, n_a = _avg_first_generation_minutes(
            sol, ev.day, WINDOW_DAYS, SOLAR_POWER_THRESHOLD_KW
        )
        if avg_b is None or avg_a is None:
            delta = None
        else:
            delta = avg_a - avg_b  # positive means "later after" (in minutes)

        label = _classify_shift(delta)
        if delta is not None:
            observed += 1
            if "≈1h shift" in label:
                likely_dst_adjusting += 1
            if "no DST shift" in label:
                likely_fixed_clock += 1

        delta_str = "N/A" if delta is None else f"{delta:+.1f}"
        print(
            f"  {ev.day.isoformat()}  {ev.kind:6s}  {_fmt_minutes(avg_b):>10s}  {n_b:3d}  "
            f"{_fmt_minutes(avg_a):>9s}  {n_a:3d}  {delta_str:>10s}   {label}"
        )

    print("\n[Solar DST Summary]")
    print(f"  Events with computable before/after averages: {observed}")
    print(f"  Classified as ≈1h shift (DST-adjusting likely): {likely_dst_adjusting}")
    print(f"  Classified as ~no shift (fixed-clock likely): {likely_fixed_clock}")
    print(
        "  Note: This is a heuristic. Weather/seasonal variation affects sunrise timing, "
        "but it should not cause an abrupt ~60 minute discontinuity right at DST boundaries."
    )

    # Do not hard-fail if the heuristic doesn't detect DST; this is a diagnostic test.
    assert observed > 0, (
        "Could not compute any before/after averages around DST events. "
        "Check that the solar dataset covers dates near DST change days and that the threshold is appropriate."
    )
