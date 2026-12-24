from pathlib import Path
import pandas as pd

# 1. Selected stations
selected_stations = [
    "DM3", "VM5", "WM2", "NM3", "JM4",
    "EM2", "SM6", "TM3", "PM7", "MM15",
    "VM4", "VM2", "VM1", "EM1", "SM9"
]

# 2. Load complete cleaned dataset
df = pd.read_csv(
    "data/processed/hk_clean_all.csv",
    parse_dates=["date"]
)

# 3. Filter selected stations
selected = df[
    df["station"].isin(selected_stations)
].copy()

selected = selected.sort_values(
    ["date", "station"]
).reset_index(drop=True)

selected["year"] = selected["date"].dt.year

# 4. Save selected dataset
selected.to_csv(
    "data/processed/hk_clean_15_stations.csv",
    index=False
)

# 5. Chronological splits
datasets = {
    "train_full": selected[
        selected["year"].between(1995, 2021)
    ].copy(),

    "train_recent": selected[
        selected["year"].between(2015, 2021)
    ].copy(),

    "validation": selected[
        selected["year"].between(2022, 2023)
    ].copy(),

    "test": selected[
        selected["year"].between(2024, 2025)
    ].copy()
}

# 6. Save splits
output_dir = Path("data/splits_15")
output_dir.mkdir(parents=True, exist_ok=True)

for name, dataset in datasets.items():

    dataset.to_csv(
        output_dir / f"{name}.csv",
        index=False
    )

    print(f"\n=== {name.upper()} ===")
    print("Shape:", dataset.shape)
    print("Stations:", dataset["station"].nunique())
    print("Zones:", dataset["zone"].nunique())
    print("Missing values:", dataset.isna().sum().sum())
    print("Start date:", dataset["date"].min())
    print("End date:", dataset["date"].max())

# 7. Validate splits
assert (
    datasets["train_full"]["date"].max()
    < datasets["validation"]["date"].min()
)

assert (
    datasets["validation"]["date"].max()
    < datasets["test"]["date"].min()
)

assert selected["station"].nunique() == 15
assert selected["zone"].nunique() == 10

# 8. Summary
print("\n=== SELECTED DATASET ===")
print("Total observations:", len(selected))
print("Stations:", selected["station"].nunique())
print("Zones:", selected["zone"].nunique())

print("\n=== OBSERVATIONS PER STATION ===")
print(selected.groupby("station").size())

print("\nStation selection completed successfully.")