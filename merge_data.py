from pathlib import Path
import pandas as pd

raw_dir = Path("data/raw")

files = [
    raw_dir / f"marine-historical-{year}-en.csv"
    for year in range(1995, 2026)
]

print("Number of expected CSV files:", len(files))

dataframes = []

for file in files:
    df = pd.read_csv(file)

    print(f"{file.name}: {df.shape}")

    dataframes.append(df)

# Merge all annual datasets
merged_df = pd.concat(dataframes, ignore_index=True)

# Save the merged dataset
output_path = raw_dir / "marine_water_quality_1995_2025.csv"

merged_df.to_csv(output_path, index=False)

print("\nFinal dataset shape:", merged_df.shape)

print("\nColumns:")
print(merged_df.columns.tolist())

print("\nFirst 5 rows:")
print(merged_df.head())

print("\nMissing values:")
print(merged_df.isnull().sum())

print("\nDataset saved:", output_path)