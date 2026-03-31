"""
Data Preprocessing Script for Blyss Customer Behavior Analysis

Reads outputs/customer_data.csv (which may contain missing values),
handles missing values and normalizes numerical features,
then saves the cleaned dataset to outputs/customer_data_cleaned.csv.
"""

import os

import numpy as np
import pandas as pd


def handle_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """Handle missing values in the dataset.

    - Booking_Frequency: fill with median
    - Avg_Spending:      fill with mean
    - Preferred_Service: drop rows (no reliable way to impute)
    - Review_Text:       drop rows (no reliable way to impute)
    - Last_Activity:     fill with most recent date
    """
    before = len(df)

    # Fill numerical columns with central tendency measures
    df["Booking_Frequency"] = df["Booking_Frequency"].fillna(
        df["Booking_Frequency"].median()
    )
    df["Avg_Spending"] = df["Avg_Spending"].fillna(
        df["Avg_Spending"].mean().round(2)
    )
    df["Last_Activity"] = df["Last_Activity"].fillna(
        df["Last_Activity"].max()
    )

    # Drop rows where categorical/text fields are missing
    df = df.dropna(subset=["Preferred_Service", "Review_Text"]).reset_index(drop=True)

    after = len(df)
    print(f"Missing values handled:")
    print(f"  Booking_Frequency -> filled with median")
    print(f"  Avg_Spending      -> filled with mean")
    print(f"  Last_Activity     -> filled with most recent date")
    print(f"  Preferred_Service -> dropped rows with missing values")
    print(f"  Review_Text       -> dropped rows with missing values")
    print(f"  Rows: {before} -> {after} ({before - after} dropped)")

    return df


def normalize_numerical(df: pd.DataFrame) -> pd.DataFrame:
    """Min-max normalize Booking_Frequency and Avg_Spending to [0, 1]."""
    for col in ["Booking_Frequency", "Avg_Spending"]:
        col_min = df[col].min()
        col_max = df[col].max()
        df[col] = ((df[col] - col_min) / (col_max - col_min)).round(4)
        print(f"Normalized {col} (range {col_min}-{col_max}) to [0, 1]")

    return df


def main():
    base_dir = os.path.join(os.path.dirname(__file__), "..", "outputs", "data")
    input_path = os.path.join(base_dir, "customer_data.csv")
    output_path = os.path.join(base_dir, "customer_data_cleaned.csv")

    print(f"Loading {os.path.abspath(input_path)} ...")
    df = pd.read_csv(input_path)
    print(f"Loaded {len(df)} rows, {df.isna().sum().sum()} total missing values\n")

    # Step 1: Handle missing values
    df = handle_missing_values(df)

    # Step 2: Normalize numerical features
    print()
    df = normalize_numerical(df)

    df.to_csv(output_path, index=False)
    print(f"\nCleaned & normalized -> {os.path.abspath(output_path)}")


if __name__ == "__main__":
    main()
