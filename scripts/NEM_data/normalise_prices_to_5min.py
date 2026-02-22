import pandas as pd

INFILE = "data/prices_vic1_trading_20200101_20251130.parquet"
OUTFILE = "data/prices_vic1_trading_5min_20200101_20251130.parquet"

df = pd.read_parquet(INFILE).copy()
df["timestamp"] = pd.to_datetime(df["timestamp"])
df = df.sort_values("timestamp").set_index("timestamp")

# Build a complete 5-minute index over the full span
full_index = pd.date_range(df.index.min(), df.index.max(), freq="5min")

# Reindex and forward-fill prices (this expands 30-min steps into 5-min steps)
df5 = df.reindex(full_index).ffill()

# Safety checks
if df5.isna().any().any():
    raise ValueError("NaNs introduced during reindex/ffill; investigate boundary conditions.")

df5 = df5.reset_index().rename(columns={"index": "timestamp"})

df5.to_parquet(OUTFILE, index=False)
print("Wrote:", OUTFILE)
print("Rows:", len(df5))
print("Start/End:", df5["timestamp"].min(), df5["timestamp"].max())
