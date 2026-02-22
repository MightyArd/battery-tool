import pandas as pd
df = pd.read_parquet("data/interval_truth_5min.parquet")

print(df.timestamp.min(), df.timestamp.max())
print("Rows:", len(df))
print("PV < export:", (df.pv_generation_kwh < df.grid_export_kwh).sum())
print("Negative load:", (df.load_total_kwh < 0).sum())
