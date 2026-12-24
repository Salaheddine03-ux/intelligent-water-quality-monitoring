from pathlib import Path
import pandas as pd

# 1. Load the dataset
df = pd.read_csv(
    "data/raw/marine_water_quality_1995_2025.csv",
    low_memory=False
)

print("Initial dataset:", df.shape)

# 2. Select surface water measurements
df = df[df["Depth"] == "Surface Water"].copy()

print("Surface water dataset:", df.shape)

# 3. Select and rename useful columns
columns = {
    "Water Control Zone": "zone",
    "Station": "station",
    "Dates": "date",
    "Sample No": "sample_no",
    "Temperature (°C)": "temperature",
    "pH": "ph",
    "Salinity (psu)": "salinity",
    "Turbidity (NTU)": "turbidity",
    "Dissolved Oxygen (mg/L)": "do_mg_l",
    "Nitrate Nitrogen (mg/L)": "nitrate",
    "Total Inorganic Nitrogen (mg/L)": "tin",
    "Orthophosphate Phosphorus (mg/L)": "orthophosphate"
}

df = df[list(columns.keys())].rename(columns=columns)

# 4. Convert dates
df["date"] = pd.to_datetime(
    df["date"],
    format="%Y-%m-%d",
    errors="coerce"
)

# 5. Define features and targets
features = [
    "temperature",
    "ph",
    "salinity",
    "turbidity",
    "do_mg_l"
]

targets = [
    "nitrate",
    "tin",
    "orthophosphate"
]

# 6. Convert features to numeric values
for col in features:
    df[col] = pd.to_numeric(df[col], errors="coerce")

# 7. Handle censored target values
for col in targets:

    values = df[col].astype("string").str.strip()

    censored = values.str.startswith("<", na=False)

    # Preserve censoring information
    df[f"{col}_censored"] = censored

    # Extract detection limits
    limits = pd.to_numeric(
        values.str.replace("<", "", regex=False),
        errors="coerce"
    )

    df[col] = pd.to_numeric(values, errors="coerce")

    # Replace censored values with half the limit
    df.loc[censored, col] = limits[censored] / 2

    print(f"{col} censored values:", censored.sum())

# 8. Check missing values
print("\nMissing values before cleaning:")
print(df.isna().sum())

# 9. Remove incomplete observations
before = len(df)

df = df.dropna(
    subset=features + targets + ["date", "station"]
)

print("\nRemoved incomplete rows:", before - len(df))

# 10. Remove exact duplicates
df = df.drop_duplicates()

# 11. Sort chronologically
df = df.sort_values(
    ["date", "station"]
).reset_index(drop=True)

# 12. Save cleaned dataset
output_path = Path("data/processed/hk_clean_all.csv")

df.to_csv(output_path, index=False)

# 13. Final validation
print("\n=== FINAL DATASET ===")
print("Shape:", df.shape)
print("Stations:", df["station"].nunique())
print("Start date:", df["date"].min())
print("End date:", df["date"].max())
print("Duplicates:", df.duplicated().sum())

print("\nMissing values:")
print(df.isna().sum())

print("\nStatistics:")
print(df[features + targets].describe())

print("\nDataset saved:", output_path)