from pathlib import Path
import pandas as pd
from nemosis import dynamic_data_compiler

CACHE_DIR = Path("data/aemo_cache")
OUT_DIR = Path("data")

START = "2020/01/01 00:00:00"
END = "2026/01/01 00:30:00"

REGIONS = ["NSW1", "QLD1", "SA1", "TAS1", "VIC1"]


def fetch_dispatch_price(start: str, end: str, cache_dir: Path) -> pd.DataFrame:
    """Fetch AEMO DISPATCHPRICE via nemosis.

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
            table_name="DISPATCHPRICE",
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
            table_name="DISPATCHPRICE",
            raw_data_location=str(cache_dir),
        )


def main():
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Downloading AEMO DISPATCHPRICE data from {START} to {END}...")
    df = fetch_dispatch_price(START, END, CACHE_DIR)

    print("Filtering to non-intervention intervals...")
    df = df[df["INTERVENTION"] == 0].copy()

    print("Parsing timestamps and converting units...")
    df["timestamp"] = pd.to_datetime(df["SETTLEMENTDATE"])
    df["spot_price_kwh"] = df["RRP"] / 1000.0  # $/MWh → $/kWh

    for region in REGIONS:
        region_df = (
            df[df["REGIONID"] == region][["timestamp", "spot_price_kwh"]]
            .sort_values("timestamp")
            .reset_index(drop=True)
        )
        out_file = OUT_DIR / f"prices_{region.lower()}_dispatch_20200101_20260101.parquet"
        region_df.to_parquet(out_file, index=False)
        print(f"Saved: {out_file}  ({len(region_df):,} rows)")


if __name__ == "__main__":
    main()
