import pandas as pd

df = pd.read_parquet("data/prices_vic1_trading_5min_20200101_20251130.parquet")

print(df.columns)
print(df.head())
print(df.tail())

# Explicit column usage
ts_col = "timestamp"
price_col = "spot_price_kwh"

df[ts_col] = pd.to_datetime(df[ts_col])
df = df.sort_values(ts_col)

print("Rows:", len(df))
print("Duplicate timestamps:", df[ts_col].duplicated().sum())
print("Missing prices:", df[price_col].isna().sum())
print("Min/Max price ($/kWh):", df[price_col].min(), df[price_col].max())

# Interval analysis
deltas = df[ts_col].diff().dropna().value_counts().sort_index()
print("\nInterval distribution:")
print(deltas.head(10))
