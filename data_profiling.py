import pandas as pd

df = pd.read_csv(
    "data/raw/marine_water_quality_1995_2025.csv",
    low_memory=False
)

print("\n=== DATASET SHAPE ===")
print(df.shape)

print("\n=== DATA TYPES ===")
print(df.dtypes)

print("\n=== DUPLICATES ===")
print(df.duplicated().sum())

print("\n=== STATIONS ===")
print("Number of stations:", df["Station"].nunique())
print(df["Station"].value_counts())

print("\n=== DEPTH DISTRIBUTION ===")
print(df["Depth"].value_counts(dropna=False))

print("\n=== WATER CONTROL ZONES ===")
print(df["Water Control Zone"].value_counts())

print("\n=== DATE EXAMPLES ===")
print(df["Dates"].head(10))

features = [
    "Temperature (°C)",
    "pH",
    "Salinity (psu)",
    "Turbidity (NTU)",
    "Dissolved Oxygen (mg/L)"
]

targets = [
    "Nitrate Nitrogen (mg/L)",
    "Total Inorganic Nitrogen (mg/L)",
    "Orthophosphate Phosphorus (mg/L)"
]

print("\n=== NUMERICAL DATA QUALITY ===")

for col in features + targets:

    values = df[col].astype("string").str.strip()

    numeric = pd.to_numeric(values, errors="coerce")

    invalid = values.notna() & numeric.isna()

    print(f"\nColumn: {col}")
    print("Missing values:", df[col].isna().sum())
    print("Non-numeric values:", invalid.sum())

    print("Non-numeric examples:")
    print(values[invalid].value_counts().head(10))

    print("Numerical statistics:")
    print(numeric.describe())