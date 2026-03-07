#!/usr/bin/env python3
"""
Script to merge missing solar data days into the existing Solar_data.csv file.

This script checks the provided new CSV files for timestamps not present in the
existing solar data file and appends any new data to make the dataset more complete.
"""

import pandas as pd
import os
from pathlib import Path

def load_existing_solar_data(filepath):
    """Load and parse the existing solar data file."""
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Existing file not found: {filepath}")

    df = pd.read_csv(filepath)
    required_cols = ['Time', 'SG5K-D_001_001/Total DC power(kW)', 'SG5K-D_001_001/Total active power(kW)']
    if not all(col in df.columns for col in required_cols):
        raise ValueError(f"Existing file missing required columns: {required_cols}")

    # Parse timestamps - handle mixed formats
    df['parsed_time'] = pd.to_datetime(df['Time'], dayfirst=True, format='mixed', errors='coerce')
    if df['parsed_time'].isna().any():
        print(f"Warning: {df['parsed_time'].isna().sum()} unparseable timestamps in existing file")
        df = df.dropna(subset=['parsed_time'])

    return df

def load_new_solar_data(filepath):
    """Load and standardize a new solar data file."""
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"New file not found: {filepath}")

    df = pd.read_csv(filepath)
    required_cols = ['timestamp_iso', 'inv_total_dc_power_w', 'inv_total_active_power_w']
    if not all(col in df.columns for col in required_cols):
        raise ValueError(f"New file missing required columns: {required_cols}")

    # Parse timestamps
    df['parsed_time'] = pd.to_datetime(df['timestamp_iso'], dayfirst=True, errors='coerce')
    if df['parsed_time'].isna().any():
        print(f"Warning: {df['parsed_time'].isna().sum()} unparseable timestamps in {Path(filepath).name}")
        df = df.dropna(subset=['parsed_time'])

    # Convert power from W to kW
    df['SG5K-D_001_001/Total DC power(kW)'] = df['inv_total_dc_power_w'] / 1000
    df['SG5K-D_001_001/Total active power(kW)'] = df['inv_total_active_power_w'] / 1000

    # Format Time column consistently
    df['Time'] = [dt.strftime('%d/%m/%Y %H:%M') for dt in df['parsed_time']]

    # Select only the columns we need
    df = df[['Time', 'parsed_time', 'SG5K-D_001_001/Total DC power(kW)', 'SG5K-D_001_001/Total active power(kW)']]

    return df

def merge_solar_data(existing_df, new_files):
    """Merge new data into existing dataframe, avoiding duplicates."""
    existing_times = set(existing_df['parsed_time'])

    new_dataframes = []
    total_new_rows = 0

    for filepath in new_files:
        try:
            new_df = load_new_solar_data(filepath)
            new_times = set(new_df['parsed_time'])

            # Find timestamps not in existing data
            unique_new_times = new_times - existing_times
            if unique_new_times:
                unique_df = new_df[new_df['parsed_time'].isin(unique_new_times)]
                new_dataframes.append(unique_df)
                total_new_rows += len(unique_df)
                # Update existing_times to include newly added timestamps
                existing_times.update(unique_new_times)
                print(f"Found {len(unique_df)} new timestamps in {Path(filepath).name}")
            else:
                print(f"No new timestamps found in {Path(filepath).name}")

        except Exception as e:
            print(f"Error processing {Path(filepath).name}: {e}")

    if new_dataframes:
        # Combine all new data
        combined_new = pd.concat(new_dataframes, ignore_index=True)

        # Combine with existing
        merged_df = pd.concat([existing_df, combined_new], ignore_index=True)

        # Sort by timestamp
        merged_df = merged_df.sort_values('parsed_time').reset_index(drop=True)

        print(f"Added {total_new_rows} new rows. Total rows: {len(merged_df)}")
        return merged_df
    else:
        print("No new data to add.")
        return existing_df

def save_solar_data(df, filepath, backup=True):
    """Save the dataframe to CSV, optionally creating a backup."""
    if backup and os.path.exists(filepath):
        backup_path = filepath + '.backup'
        os.rename(filepath, backup_path)
        print(f"Created backup: {backup_path}")

    # Save only the original columns
    output_df = df[['Time', 'SG5K-D_001_001/Total DC power(kW)', 'SG5K-D_001_001/Total active power(kW)']]
    output_df.to_csv(filepath, index=False)
    print(f"Saved updated data to: {filepath}")

def main():
    # File paths
    existing_file = r"C:\dev\battery-tool\data\Solar_data.csv"
    new_files = [
        r"C:\dev\sungrow\out\combined_missing_days_batch_ps_1020165_second99.csv",
        r"C:\dev\sungrow\out\combined_missing_days_batch_ps_1020165.csv",
        r"C:\dev\sungrow\out\combined_missing_days_batch_ps_1020165_first99.csv"
    ]

    try:
        # Load existing data
        print("Loading existing solar data...")
        existing_df = load_existing_solar_data(existing_file)
        print(f"Existing data: {len(existing_df)} rows from {existing_df['parsed_time'].min()} to {existing_df['parsed_time'].max()}")

        # Merge new data
        print("\nChecking new files for missing data...")
        merged_df = merge_solar_data(existing_df, new_files)

        # Save if there were changes
        if len(merged_df) > len(existing_df):
            print("\nSaving updated solar data...")
            save_solar_data(merged_df, existing_file)
            print("Update complete!")
        else:
            print("\nNo updates needed.")

    except Exception as e:
        print(f"Error: {e}")
        return 1

    return 0

if __name__ == "__main__":
    exit(main())