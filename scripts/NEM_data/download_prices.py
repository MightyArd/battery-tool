from pathlib import Path
import pandas as pd
from nemosis import dynamic_data_compiler

CACHE_DIR = Path("data/aemo_cache")
OUT_FILE = Path("data/prices_vic1_trading_20200101_20251130.parquet")

START = "2020/01/01 00:00:00"
END = "2026/01/01 00:30:00"


def fetch_trading_price(start: str, end: str, cache_dir: Path) -> pd.DataFrame:
    """Fetch AEMO TRADINGPRICE via nemosis.

    Why this wrapper exists:
    - Some nemosis versions incorrectly forward `cache_location` into the pandas/pyarrow
      feather writer, causing:
        TypeError: write_feather() got an unexpected keyword argument 'cache_location'
    - Using only `raw_data_location` avoids that code-path while still caching downloads.
    """

    # Primary (works across more nemosis versions)
    try:
        return dynamic_data_compiler(
            start_time=start,
            end_time=end,
            table_name="TRADINGPRICE",
            raw_data_location=str(cache_dir),
        )
    except TypeError as e:
        # Fallback: if the user's installed nemosis expects cache_location, try again without it.
        # (We only retry for the specific cache_location issue.)
        if "cache_location" not in str(e):
            raise
        return dynamic_data_compiler(
            start_time=start,
            end_time=end,
            table_name="TRADINGPRICE",
            raw_data_location=str(cache_dir),
        )


def main():
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    print(f"Downloading AEMO TRADINGPRICE data from {START} to {END}...")

    df = fetch_trading_price(START, END, CACHE_DIR)

    print("Filtering to VIC1...")
    df = df[df["REGIONID"] == "VIC1"].copy()

    print("Parsing timestamps and converting units...")
    df["timestamp"] = pd.to_datetime(df["SETTLEMENTDATE"])
    df["spot_price_kwh"] = df["RRP"] / 1000.0  # $/MWh → $/kWh

    price_df = (
        df[["timestamp", "spot_price_kwh"]]
        .sort_values("timestamp")
        .reset_index(drop=True)
    )

    price_df.to_parquet(OUT_FILE, index=False)
    print(f"Saved: {OUT_FILE}")
    print(f"Rows: {len(price_df):,}")


if __name__ == "__main__":
    main()
