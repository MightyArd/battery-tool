
from __future__ import annotations

import pandas as pd
import numpy as np

from ..utils import ensure_monotonic_unique

def load_ev_transactions(csv_path: str) -> pd.DataFrame:
    """
    Loads EV charging transactions exported from charger backend.

    Expected columns include:
      - Start (datetime)
      - End (datetime)
      - TotalChargedkWh (float)

    Returns tidy dataframe: start_ts, end_ts, energy_kwh.
    """
    df = pd.read_csv(csv_path)
    df.columns = [c.strip() for c in df.columns]
    required = ["Start", "End", "TotalChargedkWh"]
    for r in required:
        if r not in df.columns:
            raise ValueError(f"EV CSV missing required column '{r}'. Found: {list(df.columns)}")

    df["start_ts"] = pd.to_datetime(df["Start"], errors="coerce")
    df["end_ts"] = pd.to_datetime(df["End"], errors="coerce")
    df["energy_kwh"] = pd.to_numeric(df["TotalChargedkWh"], errors="coerce").fillna(0.0)

    df = df.dropna(subset=["start_ts", "end_ts"])
    df = df[df["end_ts"] > df["start_ts"]].copy()
    return df[["start_ts", "end_ts", "energy_kwh"]]

def transactions_to_5min_series(csv_path: str, freq: str = "5min") -> pd.DataFrame:
    """
    Allocates transaction energy (kWh) into 5-minute end-of-interval buckets by overlap.
    This is robust for session-based data.

    Output:
      - timestamp (end-of-interval, 5-min)
      - ev_kwh
    """
    tx = load_ev_transactions(csv_path)

    # Define the global time range
    start = tx["start_ts"].min().floor(freq)
    end = tx["end_ts"].max().ceil(freq)
    # Build end-of-interval timestamps
    idx = pd.date_range(start + pd.Timedelta(freq), end, freq=freq)

    ev = pd.DataFrame({"timestamp": idx})
    ev["ev_kwh"] = 0.0

    # For each transaction, distribute energy proportional to overlap duration
    # with each 5-min interval (represented as (t - freq, t]).
    step = pd.Timedelta(freq)

    # Vectorised-ish loop; 111 tx is small; correctness over micro-optimisation.
    for row in tx.itertuples(index=False):
        s = row.start_ts
        e = row.end_ts
        energy = float(row.energy_kwh)
        if energy <= 0:
            continue

        # Determine relevant interval ends
        first_end = (s.floor(freq) + step)
        last_end = e.ceil(freq)
        interval_ends = pd.date_range(first_end, last_end, freq=freq)

        if len(interval_ends) == 0:
            continue

        # Compute overlap seconds per interval
        overlaps = []
        for t_end in interval_ends:
            t_start = t_end - step
            overlap_start = max(t_start, s)
            overlap_end = min(t_end, e)
            overlap = max(pd.Timedelta(0), overlap_end - overlap_start)
            overlaps.append(overlap.total_seconds())

        overlaps = np.array(overlaps, dtype=float)
        total = overlaps.sum()
        if total <= 0:
            continue

        alloc = energy * overlaps / total

        # Add to ev series
        # Map interval_ends to index positions via merge
        tmp = pd.DataFrame({"timestamp": interval_ends, "alloc": alloc})
        ev = ev.merge(tmp, on="timestamp", how="left")
        ev["ev_kwh"] = ev["ev_kwh"] + ev["alloc"].fillna(0.0)
        ev = ev.drop(columns=["alloc"])

    ev = ensure_monotonic_unique(ev, "timestamp")
    return ev
