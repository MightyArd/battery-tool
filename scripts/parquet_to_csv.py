import pandas as pd

files = [
    r"C:\dev\battery-tool\data\interval_truth_5min.parquet",
    r"C:\dev\battery-tool\data\typical_year_5min.parquet",
]

for f in files:
    out = f.replace(".parquet", ".csv")
    print(f"Converting {f} ...")
    pd.read_parquet(f).to_csv(out, index=False)
    print(f"  Done -> {out}")
