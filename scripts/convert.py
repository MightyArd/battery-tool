import pandas as pd

# Define paths
input_file = r'C:\dev\battery-tool\data\interval_truth_5min.parquet'
output_file = r'C:\dev\battery-tool\data\interval_truth_5min.csv'

# Read and convert
print("Reading Parquet...")
df = pd.read_parquet(input_file)

print(f"Saving to CSV (Total rows: {len(df)})...")
df.to_csv(output_file, index=False)

print("Done! You can now open the CSV in Excel.")