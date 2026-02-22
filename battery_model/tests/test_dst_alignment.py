from __future__ import annotations

import os
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Iterable, Optional, Tuple, List

import pandas as pd


DEFAULT_JEMENA_CSV = os.environ.get(
    "JEMENA_CSV", r"data\consumption_60010522029_3011_Residential.csv"
)
DEFAULT_SOLAR_CSV = os.environ.get(
    "SOLAR_CSV", r"data\Solar_data.csv"
)

SOLAR_POWER_THRESHOLD_KW = float(os.environ.get("SOLAR_POWER_THRESHOLD_KW", "0.10"))
WINDOW_DAYS = int(os.environ.get("DST_WINDOW_DAYS", "7"))


@dataclass(frozen=True)
class DSTChangeDay:
    """Represents Victorian DST transition days.
    - DST starts: first Sunday in October (skips an hour -> 23h day)
    - DST ends: first Sunday in April (repeats an hour -> 25h day)
    """
    day: date
    kind: str  # "start" or "end"


def _first_sunday(year: int, month: int) -> date:
    d = date(year, month, 1)
    offset = (6 - d.weekday()) % 7  # Sunday=6
    return d + timedelta(days=offset)


def vic_dst_change_days(years: Iterable[int]) -> List[DSTChangeDay]:
    out: List[DSTChangeDay] = []
    for y in years:
        out.append(DSTChangeDay(day=_first_sunday(y, 10), kind="start"))
        out.append(DSTChangeDay(day=_first_sunday(y, 4), kind="end"))
    out.sort(key=lambda x: x.day)
    return out


def _require_file(path: str) -> None:
    assert os.path.exists(path), f"Missing file: {path}"


def _parse_ts_series(s: pd.Series) -> pd.Series:
    ts = pd.to_datetime(s, errors="coerce", dayfirst=False)
    assert ts.notna().any(), "Failed to parse any timestamps from the provided column."
    return ts


def _infer_jemena_timestamp_col(df: pd.DataFrame) -> str:
    candidates = []
    for c in df.columns:
        cu = c.upper()
        if "DATE" in cu or "TIME" in cu or "INTERVAL" in cu or "DATETIME" in cu:
            candidates.append(c)
    return candidates[0] if candidates else df.columns[0]


def _load_jemena_raw(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    assert len(df) > 0, "Jemena CSV is empty."
    ts_col = _infer_jemena_timestamp_col(df)
    df = df.copy()
    df["ts"] = _parse_ts_series(df[ts_col])
    df = df[df["ts"].notna()].copy()
    assert len(df) > 0, "No valid timestamps found in Jemena CSV after parsing."
    return df


def _load_solar_raw(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    assert len(df) > 0, "Solar CSV is empty."
    assert "Time" in df.columns, "Expected solar column 'Time' not found."

    power_col = "Total active power(kW)"
    assert power_col in df.columns, f"Expected solar column '{power_col}' not found."

    df = df.copy()
    df["ts"] = _parse_ts_series(df["Time"])
    df = df[df["ts"].notna()].copy()
    assert len(df) > 0, "No valid timestamps found in Solar CSV after parsing."

    df["power_kw"] = pd.to_numeric(df[power_col], errors="coerce").fillna(0.0)
    return df


def _unique_intervals_per_day(df: pd.DataFrame) -> pd.Series:
    """Counts unique timestamps per day (intervals), robust to 'two rows per interval'."""
    return df.groupby(df["ts"].dt.date)["ts"].nunique()


def _expected_normal_day_intervals(df: pd.DataFrame) -> int:
    """
    Robust baseline: median number of unique intervals/day.
    Works for:
    - Jemena files with consumption+generation rows
    - DST days present (median ignores rare 23h/25h days)
    - Duplicates
    """
    per_day = _unique_intervals_per_day(df)
    assert len(per_day) >= 10, "Not enough days to infer a normal-day interval count."
    return int(per_day.median())


def _count_unique_intervals_on_day(df: pd.DataFrame, day: date) -> int:
    return int(df.loc[df["ts"].dt.date == day, "ts"].nunique())


def _count_rows_on_day(df: pd.DataFrame, day: date) -> int:
    return int((df["ts"].dt.date == day).sum())


def _first_generation_time_minutes(df_day: pd.DataFrame, threshold_kw: float) -> Optional[int]:
    if df_day.empty:
        return None
    mask = df_day["power_kw"] > threshold_kw
    if not mask.any():
        return None
    first_ts: pd.Timestamp = df_day.loc[mask, "ts"].min()
    return int(first_ts.hour * 60 + first_ts.minute)


def _avg_first_generation_minutes(
    solar_df: pd.DataFrame,
    center_day: date,
    days: int,
    threshold_kw: float,
) -> Tuple[Optional[float], Optional[float], int, int]:
    before: List[int] = []
    after: List[int] = []

    for i in range(1, days + 1):
        d_before = center_day - timedelta(days=i)
        d_after = center_day + timedelta(days=i)

        df_b = solar_df[solar_df["ts"].dt.date == d_before]
        df_a = solar_df[solar_df["ts"].dt.date == d_after]

        mb = _first_generation_time_minutes(df_b, threshold_kw)
        ma = _first_generation_time_minutes(df_a, threshold_kw)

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


def test_dst_alignment_and_solar_first_generation_window():
    _require_file(DEFAULT_JEMENA_CSV)
    _require_file(DEFAULT_SOLAR_CSV)

    jem = _load_jemena_raw(DEFAULT_JEMENA_CSV)
    sol = _load_solar_raw(DEFAULT_SOLAR_CSV)

    # Robust expected interval counts per "normal" day
    jem_expected = _expected_normal_day_intervals(jem)
    sol_expected = _expected_normal_day_intervals(sol)

    years = sorted(set(jem["ts"].dt.year.unique()).intersection(set(sol["ts"].dt.year.unique())))
    assert years, "No overlapping years between Jemena and Solar datasets."
    dst_days = vic_dst_change_days(years)

    print("\n[DST Diagnostic] Files:")
    print(f"  Jemena: {DEFAULT_JEMENA_CSV}")
    print(f"  Solar : {DEFAULT_SOLAR_CSV}")

    print("\n[DST Diagnostic] Expected normal-day unique intervals (median):")
    print(f"  Jemena expected intervals/day: {jem_expected}")
    print(f"  Solar  expected intervals/day: {sol_expected}")

    print("\n[DST Diagnostic] DST change-day interval counts (unique timestamps):")
    print("  day         kind   jem_intervals  sol_intervals  jem_vs_norm  sol_vs_norm")

    jem_non_norm = 0
    sol_non_norm = 0
    observed = 0

    for d in dst_days:
        jem_int = _count_unique_intervals_on_day(jem, d.day)
        sol_int = _count_unique_intervals_on_day(sol, d.day)

        if jem_int == 0 and sol_int == 0:
            continue  # change day not present in either dataset

        observed += 1
        jem_flag = "non-norm" if (jem_int and jem_int != jem_expected) else "norm"
        sol_flag = "non-norm" if (sol_int and sol_int != sol_expected) else "norm"

        if jem_int and jem_int != jem_expected:
            jem_non_norm += 1
        if sol_int and sol_int != sol_expected:
            sol_non_norm += 1

        print(f"  {d.day.isoformat()}  {d.kind:5s}  {jem_int:12d}  {sol_int:12d}  {jem_flag:10s}  {sol_flag:10s}")

        avg_before, avg_after, n_b, n_a = _avg_first_generation_minutes(sol, d.day, WINDOW_DAYS, SOLAR_POWER_THRESHOLD_KW)
        print(
            f"    Solar first-gen avg (threshold>{SOLAR_POWER_THRESHOLD_KW} kW): "
            f"before({n_b}d)={_fmt_minutes(avg_before)}  after({n_a}d)={_fmt_minutes(avg_after)}"
        )

    print("\n[DST Inference Summary]")
    print(f"  Observed change days present: {observed}")
    print(f"  Jemena non-normal change-days: {jem_non_norm} / {observed}")
    print(f"  Solar  non-normal change-days: {sol_non_norm} / {observed}")
    print(
        "  Interpretation: If one dataset shows non-normal interval counts on change-days and the other does not,\n"
        "  DST handling differs. Also look for ~60min shifts in solar first-generation time across change days."
    )

    assert observed > 0, (
        "No DST change days were present in the overlapping date range of the datasets. "
        "Expand the input range or verify timestamp parsing."
    )
    assert (jem_non_norm + sol_non_norm) > 0, (
        "Neither dataset shows any non-normal interval counts on expected DST change days. "
        "This can mean both ignore DST or both were exported already normalised. Inspect printed diagnostics."
    )
