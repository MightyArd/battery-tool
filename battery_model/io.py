import pandas as pd


def load_timeseries_csv(path: str) -> pd.DataFrame:
    """
    Load a half-hourly timeseries CSV.

    Expected columns:
      - timestamp
      - pv_kwh
      - load_kwh
    """
    df = pd.read_csv(path, parse_dates=["timestamp"])
    df = df.set_index("timestamp").sort_index()

    return df
