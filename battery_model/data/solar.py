from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
import pandas as pd

from ..utils import ensure_monotonic_unique
from .dst_rules import VicDSTRule, to_dst_neutral_time


@dataclass(frozen=True)
class SolarLoadDiagnostics:
    inferred_interval_minutes: int
    n_rows_in: int
    n_rows_parsed_time: int
    n_rows_out_5min: int
    n_missing_power: int
    n_bad_timestamps: int


def _parse_time_mixed(series: pd.Series, *, dayfirst: bool = True) -> pd.Series:
    """Parse timestamps robustly for mixed formats.

    Observed formats include:
      - 24/12/2020 0:05
      - 27/Dec/2025 23:55

    Requires pandas >= 2 for format='mixed'. Unparseable rows become NaT.
    """
    return pd.to_datetime(series, dayfirst=dayfirst, errors="coerce", format="mixed")


def _infer_interval_minutes(ts: pd.Series) -> int:
    ts = pd.to_datetime(ts).sort_values()
    diffs = ts.diff().dropna()
    if diffs.empty:
        return 5
    mins = int(round(diffs.median().total_seconds() / 60.0))
    if mins < 1:
        mins = 1
    nearest5 = int(round(mins / 5.0) * 5)
    if nearest5 >= 5 and abs(nearest5 - mins) <= 1:
        mins = nearest5
    return mins


def _expand_interval_energy_to_5min(
    df: pd.DataFrame,
    ts_col: str,
    energy_col: str,
    interval_minutes: int,
) -> pd.DataFrame:
    """Expand interval-end energy to 5-minute interval-end energy.

    Assumes df[ts_col] is the END of each interval and energy_col is energy over
    the preceding interval_minutes.
    """
    if interval_minutes % 5 != 0:
        raise ValueError(f"interval_minutes={interval_minutes} is not divisible by 5")

    n = interval_minutes // 5
    if n == 1:
        return df[[ts_col, energy_col]].copy()

    ts_end = pd.to_datetime(df[ts_col])
    energy = pd.to_numeric(df[energy_col], errors="coerce").fillna(0.0)

    offsets = pd.to_timedelta(np.arange(n - 1, -1, -1) * 5, unit="m")
    ts_rep = np.repeat(ts_end.values, n)
    off_rep = np.tile(offsets.values, len(ts_end))

    out_ts = pd.to_datetime(ts_rep) - pd.to_timedelta(off_rep)
    out_energy = np.repeat((energy / n).values, n)

    out = pd.DataFrame({ts_col: out_ts, energy_col: out_energy})
    out = out.groupby(ts_col, as_index=False)[energy_col].sum()
    return out


def load_solar_to_5min(
    csv_path: str,
    *,
    dayfirst: bool = True,
    power_col: Optional[str] = None,
    shift_to_interval_end: bool = False,
    assume_dst_adjusted: bool = True,
    dst_changeover_hour: int = 4,
    to_dst_neutral: bool = True,
    max_bad_timestamp_fraction: float = 0.02,
    verbose: bool = True,
) -> Tuple[pd.DataFrame, SolarLoadDiagnostics]:
    """Load Sungrow/iSolarCloud solar export and return 5-minute PV interval energy in kWh.

    This is the authoritative solar pathway for the model (supersedes the previous 30-minute path).

    Behaviour:
      - Robust parsing for mixed timestamp formats (format='mixed')
      - Infers native interval length (expects 5 minutes)
      - Converts kW -> kWh using inferred interval length
      - Expands to 5-minute intervals if the source interval > 5
      - Optionally applies DST-neutralisation using VicDSTRule(changeover_hour=4)

    Notes:
      - For true 5-minute exports, keep shift_to_interval_end=False to avoid a +5 minute phase shift.
      - If timestamp parsing fails for a large fraction of rows, this fails fast (no silent dropping).
    """

    df = pd.read_csv(csv_path)
    if "Time" not in df.columns:
        raise ValueError("Solar CSV missing required 'Time' column.")

    n_in = len(df)

    # Choose a power column (prefer Total active power(kW))
    if power_col is None:
        exact = [c for c in df.columns if c.strip().lower() == "total active power(kw)".lower()]
        if exact:
            power_col = exact[0]
        else:
            candidates = [c for c in df.columns if "active power" in c.lower() and "(kw" in c.lower()]
            if not candidates:
                candidates = [c for c in df.columns if c != "Time" and "(kw" in c.lower()]
            if not candidates:
                raise ValueError("Solar CSV has no obvious kW power column.")
            power_col = candidates[0]

    ts = _parse_time_mixed(df["Time"], dayfirst=dayfirst)
    n_parsed = int(ts.notna().sum())
    n_bad = int(ts.isna().sum())

    if verbose and n_in:
        bad_frac = n_bad / n_in
        print(f"[solar] Parsed timestamps: {n_parsed}/{n_in} (bad={n_bad}, {bad_frac:.2%})")
        if bad_frac > max_bad_timestamp_fraction:
            examples = df.loc[ts.isna(), "Time"].head(5).tolist()
            raise ValueError(
                f"Solar timestamp parse failure too high: {bad_frac:.2%} bad. "
                f"Examples: {examples}"
            )

    df = df.copy()
    df["timestamp"] = ts
    df = df.dropna(subset=["timestamp"]).copy()
    df = df.sort_values("timestamp")

    inferred_minutes = _infer_interval_minutes(df["timestamp"])

    if shift_to_interval_end:
        df["timestamp"] = df["timestamp"] + pd.Timedelta(minutes=inferred_minutes)

    if assume_dst_adjusted and to_dst_neutral:
        rule = VicDSTRule(changeover_hour=int(dst_changeover_hour))
        df["timestamp"] = to_dst_neutral_time(df["timestamp"], rule=rule)

    power_kw = pd.to_numeric(df[power_col], errors="coerce")
    n_missing_power = int(power_kw.isna().sum())
    power_kw = power_kw.fillna(0.0)

    df["pv_generation_kwh_interval"] = power_kw * (inferred_minutes / 60.0)

    out = (
        df[["timestamp", "pv_generation_kwh_interval"]]
        .groupby("timestamp", as_index=False)
        .sum()
    )

    out = _expand_interval_energy_to_5min(
        out,
        ts_col="timestamp",
        energy_col="pv_generation_kwh_interval",
        interval_minutes=inferred_minutes,
    )

    out = out.rename(columns={"pv_generation_kwh_interval": "pv_generation_kwh"})
    out = ensure_monotonic_unique(out, "timestamp")
    out = out[["timestamp", "pv_generation_kwh"]]

    diag = SolarLoadDiagnostics(
        inferred_interval_minutes=int(inferred_minutes),
        n_rows_in=int(n_in),
        n_rows_parsed_time=int(n_parsed),
        n_rows_out_5min=int(len(out)),
        n_missing_power=int(n_missing_power),
        n_bad_timestamps=int(n_bad),
    )

    return out, diag


def solar_to_5min(
    csv_path: str,
    dayfirst: bool = True,
    shift_to_interval_end: bool = False,
    assume_dst_adjusted: bool = True,
    dst_changeover_hour: int = 4,
    to_dst_neutral: bool = True,
) -> pd.DataFrame:
    """Convenience wrapper returning only the canonical 5-minute PV series."""

    df5, _diag = load_solar_to_5min(
        csv_path,
        dayfirst=dayfirst,
        shift_to_interval_end=shift_to_interval_end,
        assume_dst_adjusted=assume_dst_adjusted,
        dst_changeover_hour=dst_changeover_hour,
        to_dst_neutral=to_dst_neutral,
        verbose=True,
    )

    return df5
