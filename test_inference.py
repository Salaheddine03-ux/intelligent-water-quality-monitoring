import pandas as pd
import math
import json

from inference import predict, FEATURES

# Load real observations
df = pd.read_csv("data/splits_15/test.csv")

# Select 5 different stations
samples = df.drop_duplicates("station").sample(
    n=5,
    random_state=42
)

results = []

for _, row in samples.iterrows():

    reading = {
        "station": row["station"],
        "date": row["date"],
        **{
            feature: float(row[feature])
            for feature in FEATURES
        }
    }

    result = predict(reading)

    for target in ["nitrate", "tin"]:

        value = result[f"{target}_estimated"]

        assert math.isfinite(value)
        assert value >= 0

    results.append({
        "station": row["station"],
        "date": row["date"],
        "nitrate_actual": row["nitrate"],
        "nitrate_estimated": result["nitrate_estimated"],
        "tin_actual": row["tin"],
        "tin_estimated": result["tin_estimated"]
    })

    print(json.dumps(result, indent=4))

results_df = pd.DataFrame(results)

print("\n=== ACTUAL VS ESTIMATED ===")
print(results_df.to_string(index=False))

results_df.to_csv(
    "outputs/metrics/inference_test_results.csv",
    index=False
)

print("\nAll 5 inference tests passed successfully.")