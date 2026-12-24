from pathlib import Path
import pandas as pd

df = pd.read_csv(
    "data/splits_15/test.csv"
)

columns = [
    "station",
    "date",
    "temperature",
    "ph",
    "salinity",
    "turbidity",
    "do_mg_l"
]

demo = df[columns].copy()

demo = demo.sort_values(
    ["date", "station"]
).reset_index(drop=True)

output = Path("data/processed/hk_demo.csv")

demo.to_csv(output, index=False)

print("=== DEMO DATASET ===")
print("Observations:", len(demo))
print("Stations:", demo["station"].nunique())
print("Missing values:", demo.isna().sum().sum())
print(demo.head().to_string(index=False))
print("\nSaved to:", output)