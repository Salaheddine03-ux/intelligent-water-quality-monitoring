from pathlib import Path

import pandas as pd
import numpy as np

from inference_v2 import predict

df = pd.read_csv("data/splits_15/test.csv")

targets = [
    "nitrate",
    "tin",
    "orthophosphate"
]

results = []
errors = []
physical_violations = 0

for index, row in df.iterrows():

    reading = {
        "station": row["station"],
        "date": row["date"],
        "temperature": row["temperature"],
        "ph": row["ph"],
        "salinity": row["salinity"],
        "turbidity": row["turbidity"],
        "do_mg_l": row["do_mg_l"]
    }

    try:

        prediction = predict(reading)

        result = {
            "station": row["station"],
            "date": row["date"]
        }

        for target in targets:

            value = prediction[f"{target}_estimated"]

            assert np.isfinite(value)
            assert value >= 0

            result[f"{target}_actual"] = row[target]

            result[f"{target}_estimated"] = value

        consistent = (
            prediction["tin_estimated"]
            >= prediction["nitrate_estimated"]
        )

        result["physical_consistency"] = consistent

        if not consistent:
            physical_violations += 1

        results.append(result)

    except Exception as e:

        errors.append({
            "index": index,
            "error": str(e)
        })

# Save results

output_dir = Path("outputs/metrics")

output_dir.mkdir(parents=True, exist_ok=True)

pd.DataFrame(results).to_csv(
    output_dir / "inference_test_results_v2.csv",
    index=False
)

print("\n=== INFERENCE TEST V2 ===")

print("Total observations:", len(df))
print("Successful predictions:", len(results))
print("Failed predictions:", len(errors))

print(
    "Physical consistency violations:",
    physical_violations
)

if results:

    print(
        "Physical consistency rate (%):",
        100 * (
            1 - physical_violations / len(results)
        )
    )

# Invalid input tests

valid_reading = {
    "station": "DM3",
    "date": "2025-01-15",
    "temperature": 23.5,
    "ph": 8.1,
    "salinity": 28.4,
    "turbidity": 5.2,
    "do_mg_l": 6.8
}

invalid_cases = {
    "Unknown station": {
        **valid_reading,
        "station": "UNKNOWN"
    },
    "Invalid pH": {
        **valid_reading,
        "ph": 20
    },
    "Negative turbidity": {
        **valid_reading,
        "turbidity": -5
    },
    "Invalid date": {
        **valid_reading,
        "date": "invalid"
    },
    "Missing temperature": {
        k: v
        for k, v in valid_reading.items()
        if k != "temperature"
    },
    "Non-finite value": {
        **valid_reading,
        "temperature": float("nan")
    }
}

print("\n=== INVALID INPUT TESTS ===")

passed = 0

for name, reading in invalid_cases.items():

    try:

        predict(reading)

        print(f"FAIL: {name}")

    except (ValueError, TypeError):

        print(f"PASS: {name}")

        passed += 1

print(
    f"\nInvalid input tests passed: "
    f"{passed}/{len(invalid_cases)}"
)

print("\nInference testing completed.")