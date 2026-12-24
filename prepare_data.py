from pathlib import Path
import pandas as pd

# 1. Load cleaned dataset
df = pd.read_csv(
    "data/processed/hk_clean_all.csv",
    parse_dates=["date"]
)

df = df.sort_values("date").reset_index(drop=True)

df["year"] = df["date"].dt.year

# 2. Define features and targets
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

# 3. Chronological split
train_full = df[df["year"].between(1995, 2021)].copy()

train_recent = df[df["year"].between(2015, 2021)].copy()

validation = df[df["year"].between(2022, 2023)].copy()

test = df[df["year"].between(2024, 2025)].copy()

# 4. Create output directory
output_dir = Path("data/splits")
output_dir.mkdir(parents=True, exist_ok=True)

datasets = {
    "train_full": train_full,
    "train_recent": train_recent,
    "validation": validation,
    "test": test
}

# 5. Validate chronological separation
assert train_full["date"].max() < validation["date"].min()
assert train_recent["date"].max() < validation["date"].min()
assert validation["date"].max() < test["date"].min()

# 6. Save datasets
for name, dataset in datasets.items():

    dataset.to_csv(
        output_dir / f"{name}.csv",
        index=False
    )

    print(f"\n=== {name.upper()} ===")
    print("Shape:", dataset.shape)
    print("Stations:", dataset["station"].nunique())
    print("Start date:", dataset["date"].min())
    print("End date:", dataset["date"].max())
    print("Missing values:", dataset.isna().sum().sum())

# 7. Check station coverage
for name, train in [
    ("Full history", train_full),
    ("Recent history", train_recent)
]:
    unseen = set(test["station"]) - set(train["station"])

    print(f"\nUnseen test stations - {name}:")
    print(sorted(unseen))

# 8. Verify total observations
assert len(train_full) + len(validation) + len(test) == len(df)

print("\nFeatures:", features)
print("Targets:", targets)

print("\nData preparation completed successfully.")